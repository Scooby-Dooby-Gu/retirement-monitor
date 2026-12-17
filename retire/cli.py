"""Command line: python -m retire <command>"""
from __future__ import annotations

import argparse
import json
import logging
import plistlib
import subprocess
import sys
import traceback
from datetime import datetime, time, timedelta
from pathlib import Path

from . import db, fmt, jobs, market, notify, portfolio
from .config import DATA_DIR, ROOT, load_settings

log = logging.getLogger("retire")
LABEL = "com.retirement-monitor.tick"


def _setup_logging(verbose: bool) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    handlers = [logging.FileHandler(DATA_DIR / "monitor.log"), logging.StreamHandler(sys.stderr)]
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "yfinance", "openai", "httpcore", "urllib3", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_status(settings, args) -> None:
    closes = market.fetch_closes(settings.all_symbols, period="1mo")
    snap = portfolio.snapshot(settings, closes)
    print(f"As of {snap['as_of']} (delayed)\n")
    print(f"{'':6} {'price':>9} {'day':>7} {'value':>10} {'weight':>7} {'vs cost':>8}")
    for h in snap["holdings"]:
        print(f"{h['ticker']:6} {h['price']:9.2f} {fmt.pct(h['day_pct']):>7} {fmt.money(h['value']):>10} "
              f"{h['weight']:6.1f}% {fmt.pct(h['unrealized_pct']):>8}")
    print()
    for a in snap["accounts"].values():
        print(f"{a['owner']:10} {fmt.money(a['value']):>10}  day {fmt.signed_money(a['day_change'])}")
    print(f"{'Total':10} {fmt.money(snap['total_value']):>10}  day {fmt.signed_money(snap['day_change'])}  "
          f"vs cost {fmt.signed_money(snap['total_value'] - snap['cost_basis'])}")


def cmd_check(settings, args) -> None:
    summary = jobs.run_check(settings, dry_run=args.dry_run, force=args.force, ignore_closed=args.ignore_closed)
    if args.verbose:
        print(json.dumps(summary, indent=2, default=str))
    else:
        for m in summary.get("moves", []):
            flag = "  <-- FLAGGED" if m["flagged"] else ""
            print(f"{m['ticker']:5} {m['raw_pct']:+6.2f}%  vs {m['benchmark']} {m['benchmark_pct']:+6.2f}%  "
                  f"abnormal {m['abnormal_pct']:+6.2f}%  z {m['z']:+5.2f}{flag}")
        print(json.dumps({k: v for k, v in summary.items() if k != "moves"}, indent=2, default=str))


def cmd_recap(settings, args) -> None:
    if args.month:
        year, month = map(int, args.month.split("-"))
    else:
        year, month = jobs.previous_month(datetime.now(settings.tz).date())
    print(json.dumps(jobs.run_recap(settings, year, month, dry_run=args.dry_run), indent=2, default=str))


def cmd_tick(settings, args) -> None:
    """Called every 15 minutes by launchd. Runs whatever is due; catches up after the Mac wakes from sleep."""
    now = datetime.now(settings.tz)
    sched = settings.schedule
    _flush_outbox(settings)

    # The lead trader's Discord: every leadwatch.every_minutes within leadwatch.hours, any day (config leadwatch).
    try:  # retire/lead is private and not in the public repo; without it the tick skips the watcher
        from .lead import watch as leadwatch
    except ImportError:
        leadwatch = None
    fw_slot = leadwatch.due_slot(settings, now) if leadwatch else None
    if fw_slot:
        with db.connect() as conn:
            fw_done = db.run_done(conn, "leadwatch", fw_slot)
        if not fw_done:
            _guarded(settings, "leadwatch", [fw_slot], lambda: leadwatch.run(settings))

    if now.weekday() < 5:
        due = []
        for hhmm in sched["check_times"]:
            slot_time = datetime.combine(now.date(), time.fromisoformat(hhmm), settings.tz)
            slot = f"{now:%Y-%m-%d}T{hhmm}"
            with db.connect() as conn:
                done = db.run_done(conn, "check", slot)
            if not done and slot_time <= now <= slot_time + timedelta(hours=4):
                due.append(slot)
        if due:
            _guarded(settings, "check", due, lambda: jobs.run_check(settings))

        # Learning loop: once a trading day, after the last check.
        learn_at = time.fromisoformat((settings.raw.get("learning") or {}).get("time", "16:45"))
        slot = f"{now:%Y-%m-%d}"
        with db.connect() as conn:
            learn_done = db.run_done(conn, "learn", slot)
        if (settings.raw.get("learning") or {}).get("enabled", True) and not learn_done and now.time() >= learn_at:
            _guarded(settings, "learn", [slot], lambda: jobs.run_learn(settings))

        # Trend signals (retire/regime.py): buy-back emails daily, market regime once a month. After the close.
        from . import regime
        rc = regime.cfg(settings)
        with db.connect() as conn:
            trend_done = db.run_done(conn, "trend", slot)
        if rc["enabled"] and not trend_done and now.time() >= time.fromisoformat(rc["time"]):
            _guarded(settings, "trend", [slot], lambda: regime.run(settings))

    # Weekly risk review: on the configured day and time, or the first tick after it in the same week.
    wk = settings.raw.get("weekly_review") or {}
    if wk.get("enabled", True):
        day = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"].index(wk.get("day", "fri")[:3].lower())
        at = time.fromisoformat(wk.get("time", "17:00"))
        iso = now.isocalendar()
        slot = f"{iso.year}-W{iso.week:02d}"
        with db.connect() as conn:
            wk_done = db.run_done(conn, "weekly", slot)
        if not wk_done and (now.weekday() > day or (now.weekday() == day and now.time() >= at)):
            _guarded(settings, "weekly", [slot], lambda: jobs.run_weekly(settings))

    y, m = jobs.previous_month(now.date())
    recap_slot = f"{y}-{m:02d}"
    recap_at = time.fromisoformat(sched["recap_time"])
    with db.connect() as conn:
        recap_done = db.run_done(conn, "recap", recap_slot)
    if not recap_done and now.day >= sched["recap_day"] and now.time() >= recap_at:
        _guarded(settings, "recap", [recap_slot], lambda: jobs.run_recap(settings, y, m))


def _flush_outbox(settings) -> None:
    """Resend emails that failed earlier. Runs on every tick, outside the check/recap windows."""
    try:
        result = notify.flush_outbox()
    except Exception:  # noqa: BLE001
        log.exception("outbox flush failed")
        return
    if result["sent"] or result["gave_up"]:
        log.info("outbox: %s", result)
    if result["gave_up"]:
        jobs.send_failure(settings, "outbox", "Gave up resending after 7 days:\n" + "\n".join(result["gave_up"]))


def _guarded(settings, kind: str, slots: list[str], fn) -> None:
    try:
        summary = fn()
        status = summary.get("status", "ok")
        detail = json.dumps({k: v for k, v in summary.items() if k != "moves"}, default=str)
        log.info("%s %s -> %s", kind, slots, detail)
        problems = list(summary.get("errors", []))
        problems += [f"{a['ticker']}: {a['result']}" for a in summary.get("alerts", [])
                     if str(a.get("result", "")).startswith("queued")]
        if str(summary.get("result", "")).startswith("queued"):
            problems.append(f"recap: {summary['result']}")
        if problems:
            jobs.send_failure(settings, kind, "Some emails or tickers had problems (queued emails are retried "
                              "every 15 minutes):\n" + "\n".join(problems))
    except Exception:  # noqa: BLE001
        status, detail = "error", traceback.format_exc()
        log.error("%s failed:\n%s", kind, detail)
        jobs.send_failure(settings, kind, detail)
    with db.connect() as conn:
        for slot in slots:
            db.record_run(conn, kind, slot, status, detail[:4000])


def cmd_test_email(settings, args) -> None:
    html = notify.render("failure.html", kind="test", error="This is a test email. If you can read it, delivery works.",
                         when=datetime.now(settings.tz).strftime("%Y-%m-%d %H:%M"))
    print(notify.send("Retirement monitor: test email", html, kind="test", dry_run=args.dry_run))


def cmd_bench(settings, args) -> None:
    """Compare models/backends on the triage task: speed and valid-JSON rate."""
    from . import llm, triage
    from .detector import Move
    from .news import Item

    move = Move("FIG", "IGV", "2026-09-03", 18.1, -12.4, -0.6, 1.4, -11.6, -4.8, True)
    items = [
        Item("filing", "8-K filed 2026-09-03 (items 2.02,9.01)", "SEC EDGAR", "2026-09-03", "https://sec.gov/x", "earnings results"),
        Item("headline", "Figma shares slide after revenue outlook disappoints investors", "Reuters", "2026-09-03T21:10", "https://example.com/1"),
        Item("headline", "Figma beats on quarterly revenue but trims full-year growth forecast", "CNBC", "2026-09-03T20:30", "https://example.com/2"),
        Item("headline", "Software stocks mixed as Treasury yields edge higher", "MarketWatch", "2026-09-03T15:00", "https://example.com/3"),
    ]
    prompt = triage._prompt(move, "Figma", items)
    models = args.models or [settings.llm["model"]]
    for model in models:
        base_url, _, name = model.rpartition("@") if "@" in model else (settings.llm["base_url"], "", model)
        cfg = settings.llm | {"model": name, "base_url": base_url, "fallback_model": None}
        if base_url != settings.llm["base_url"]:
            cfg.pop("server", None)  # the managed llama-server only serves the configured base_url
        times, tries, ok = [], [], 0
        for _ in range(args.runs):
            t0 = datetime.now()
            try:
                result, meta = llm.structured(cfg, triage.SYSTEM, prompt, triage.Triage, check=triage._check(items), purpose="bench")
                ok += 1
                tries.append(meta["attempt"])
                last = result
            except llm.LLMError as exc:
                last = exc
            times.append((datetime.now() - t0).total_seconds())
        print(f"\n{name} @ {base_url}\n  valid {ok}/{args.runs} (attempts needed: {tries}), "
              f"seconds {', '.join(f'{t:.1f}' for t in times)}")
        print(f"  last: {last.model_dump() if hasattr(last, 'model_dump') else last}")


def cmd_prices(settings, args) -> None:
    """Store daily open/high/low/close for every holding and benchmark, from the project start to today."""
    from . import analytics

    summary = analytics.update_prices(settings.all_symbols, start=args.start)
    for sym, s in sorted(summary.items()):
        print(f"{sym:5} {s['rows']:4} days  {s['first']} .. {s['last']}")
    missing = sorted(set(settings.all_symbols) - set(summary))
    if missing:
        print(f"No data for: {', '.join(missing)}")
    if args.csv and summary:
        bars = analytics.load_ohlc(start=args.start)
        out = DATA_DIR / "prices_ohlc.csv"
        pd_rows = [b.assign(symbol=sym) for sym, b in bars.items()]
        import pandas as pd
        pd.concat(pd_rows).reset_index()[["symbol", "date", "open", "high", "low", "close", "adj_close", "volume"]] \
            .to_csv(out, index=False)
        print(f"Wrote {out}")


def cmd_risk(settings, args) -> None:
    from . import analytics

    closes = market.fetch_closes(settings.all_symbols, period="2y")
    rep = analytics.risk_report(settings, closes, lookback=args.lookback, as_of=args.as_of, level=args.level)
    if args.json:
        print(json.dumps(rep, indent=2, default=float))
        return
    conf = int(rep["confidence"] * 100)
    print(f"Risk as of {rep['as_of']} ({rep['lookback_days']} trading days from {rep['start']}; "
          f"current share counts, both accounts)\n")
    print(f"{'':6} {'value':>10} {'weight':>7} {'vol/yr':>7} {'vol60d':>7} {'beta':>5} {'β sect':>6} "
          f"{'VaR'+str(conf):>7} {'CVaR':>6} {'VaR $':>8} {'risk%':>6} {'maxDD':>7}")
    for h in rep["holdings"]:
        print(f"{h['ticker']:6} {fmt.money(h['value']):>10} {h['weight']:6.1f}% {h['vol_ann']:6.0f}% "
              f"{h['vol_60d_ann']:6.0f}% {h['beta_spy']:5.2f} {h['beta_sector']:6.2f} {h['var_1d_pct']:6.1f}% "
              f"{h['cvar_1d_pct']:5.1f}% {fmt.money(h['var_1d_usd']):>8} {h['risk_contrib_pct']:5.0f}% "
              f"{h['max_drawdown_pct']:6.0f}%")
    p = rep["portfolio"]
    print(f"\nPortfolio {fmt.money(p['value'])}: volatility {p['vol_ann']:.0f}%/yr, beta to {rep['market']} "
          f"{p['beta_spy']:.2f}, max drawdown {p['max_drawdown_pct']:.0f}%")
    print(f"  1-day {conf}% VaR {p['var_1d_pct']:.1f}% ({fmt.money(p['var_1d_usd'])}); expected shortfall "
          f"{p['cvar_1d_pct']:.1f}% ({fmt.money(p['cvar_1d_usd'])}); 10-day VaR {fmt.money(p['var_10d_usd'])}")
    print(f"  Diversification ratio {p['diversification_ratio']:.2f} (1.0 = none); most correlated: "
          + ", ".join(f"{c['a']}/{c['b']} {c['corr']:.2f}" for c in p["top_correlations"]))
    print("\nVaR = loss not exceeded on 95% of days (historical). CVaR = average loss on the worst 5% of days. "
          "risk% = share of portfolio variance.")


def cmd_decide(settings, args) -> None:
    """Ask the outside models for SELL/HOLD on alerts and log the answers."""
    from . import decide

    with db.connect() as conn:
        alerts = [db.get_alert(conn, i) for i in args.alert] if args.alert else db.all_alerts(conn)
    alerts = [a for a in alerts if a is not None]
    if args.show:
        with db.connect() as conn:
            for a in alerts:
                print(f"#{a['id']} {a['date']} {a['ticker']} {a['raw_pct']:+.1f}%")
                for r in db.decisions_for(conn, a["id"]).values():
                    print(decide.describe(r))
        return
    closes = _closes_for(settings, args)
    for a in alerts:
        rows = decide.decide_alert(settings, a["id"], closes, mode="backfill", models=args.models, redo=args.redo)
        status = ", ".join(f"{r['model']} {r.get('decision') or 'ERROR'}" for r in rows) or "already decided"
        print(f"#{a['id']} {a['date']} {a['ticker']} {a['raw_pct']:+.1f}%: {status}")
        for r in rows:
            if r.get("error"):
                print(f"    {r['model']}: {r['error']}")


def _closes_for(settings, args):
    """Live database: fresh prices. A test database (--db): its stored prices only, no network."""
    if not args.db:
        return market.fetch_closes(settings.all_symbols, period="2y")
    import pandas as pd
    with db.connect() as conn:
        rows = conn.execute("SELECT symbol, date, close FROM prices").fetchall()
    closes = pd.DataFrame([tuple(r) for r in rows], columns=["symbol", "date", "close"]) \
        .pivot(index="date", columns="symbol", values="close")
    closes.index = pd.to_datetime(closes.index)
    return closes.sort_index()


def cmd_evalset(settings, args) -> None:
    from . import evalset

    out = Path(args.out)
    print(json.dumps(evalset.build(settings, out, start=args.start, limit=args.limit), indent=2))
    print(f"Next: python -m retire --db {out} decide --models opus jev opus_v2 jev_v2\n"
          f"      python -m retire --db {out} backtest --no-update")


def cmd_backtest(settings, args) -> None:
    from . import analytics, backtest

    if not (args.no_update or args.db):
        analytics.update_prices(settings.tickers + ["SPY"])
    rows = backtest.evaluate(settings)
    if not rows:
        print("Nothing to score yet: run `retire prices` and `retire decide` first.")
        return
    horizons = backtest.HORIZONS + ([] if args.db else ["latest"])
    for rel in (False, True):
        print("\n" + ("=" * 20) + (" VERSUS THE S&P 500 (did the stock lag SPY?) " if rel else
                                     " ANY LOSS (was the stock lower?) ") + "=" * 20)
        _print_backtest(backtest, rows, horizons, args, rel)
    path = backtest.write_csv(rows, DATA_DIR / (f"{Path(args.db).stem}_backtest.csv" if args.db else "backtest.csv"))
    print(f"\nValue added = dollars saved (or lost) versus holding, at both accounts' share counts; versus the "
          f"S&P 500 it assumes the sale went into SPY. Per-alert detail: {path}")


def _print_backtest(backtest, rows, horizons, args, rel) -> None:
    for h in horizons:
        summ = backtest.summarize(rows, h, common_only=not args.all, relative=rel)
        if not summ:
            print(f"\n{h} trading days: no completed alerts yet")
            continue
        label = "to latest close" if h == "latest" else f"{h} trading day{'s' if h != 1 else ''} after the alert"
        star = "  (primary ranking)" if h == backtest.PRIMARY else ""
        print(f"\n{label}, {summ[0]['n']} alerts{star}")
        print(f"  {'rank':4} {'model':12} {'sells':>5} {'hit rate':>8} {'value added':>12} {'Brier':>6}")
        rank = 0
        for s in summ:
            base = s["model"] in backtest.BASELINES
            rank += 0 if base else 1
            print(f"  {'' if base else rank:<4} {s['model']:12} {s['sells']:5} {s['hit_rate_pct']:7.0f}% "
                  f"{fmt.signed_money(s['value_added_usd']):>12} {s['brier']:6.3f}")


def cmd_usage(settings, args) -> None:
    """Opus API usage and cost: totals, by purpose, by month."""
    from . import usage

    added = usage.sync_decisions()
    if added:
        print(f"(added {added} earlier Opus decision{'s' if added != 1 else ''} from their saved responses)\n")
    t = usage.totals(days=args.days, month=args.month)
    window = f"{args.month}" if args.month else (f"last {args.days} days" if args.days else "all time")
    print(f"Opus API usage, {window}: {t['calls']} calls, ${t['cost_usd']:,.2f}")
    print(f"  tokens: {t['input_tokens']:,} input, {t['cache_write_tokens']:,} cache write, "
          f"{t['cache_read_tokens']:,} cache read, {t['output_tokens']:,} output (incl. thinking)")
    if t["by_purpose"]:
        print(f"\n  {'purpose':10} {'calls':>5} {'tokens in':>10} {'out':>8} {'cost':>9}")
        for k, v in sorted(t["by_purpose"].items()):
            print(f"  {k:10} {v['calls']:5} {v['input_tokens']:10,} {v['output_tokens']:8,} {'$%.2f' % v['cost_usd']:>9}")
    if t["agent_runs"]:
        print(f"\n  {t['agent_runs']} Opus investigation{'s' if t['agent_runs'] != 1 else ''}, "
              f"${t['by_purpose']['agent']['cost_usd'] / t['agent_runs']:.2f} each on average")
    if not args.month and not args.days:
        with db.connect() as conn:
            months = conn.execute("SELECT substr(created_at, 1, 7) m, COUNT(*) n, SUM(cost_usd) c FROM api_usage"
                                  " GROUP BY m ORDER BY m").fetchall()
        if months:
            print("\n  by month: " + ", ".join(f"{r['m']} ${r['c']:.2f} ({r['n']})" for r in months))
    from . import escalate
    c = escalate.cfg(settings)
    print(f"\nMonth to date ${usage.month_to_date_usd():,.2f} of the ${c['monthly_budget_usd']:,.2f} monthly budget "
          f"(config.yaml escalation.monthly_budget_usd). Prices: config.yaml anthropic_pricing.")


def cmd_plans(settings, args) -> None:
    """List Opus's proposed plans, or record your answer. Nothing is ever traded."""
    from . import agent

    words = list(args.words)
    args.action = words.pop(0) if words and words[0] in ("list", "approve", "reject") else "list"
    try:
        args.id = int(words[0]) if words else None
    except ValueError:
        sys.exit(f"expected a plan number, got {words[0]!r}")
    with db.connect() as conn:
        if args.action in ("approve", "reject"):
            if not args.id:
                sys.exit("give a plan number, e.g. retire plans approve 3")
            if db.get_plan(conn, args.id) is None:
                sys.exit(f"no plan #{args.id}")
            db.set_plan_status(conn, args.id, "approved" if args.action == "approve" else "rejected", args.note or "")
            print(f"Plan #{args.id} {args.action}d. Nothing was traded; place any trades at the broker yourself.")
            return
        rows = [db.get_plan(conn, args.id)] if args.id else db.list_plans(conn, None if args.all else "pending")
    rows = [r for r in rows if r is not None]
    if not rows:
        print(f"No plan #{args.id}." if args.id else "No pending plans." if not args.all else "No plans yet.")
        return
    for r in rows:
        p = agent.plan_for_email(settings, r)
        what = r["ticker"] or "portfolio"
        print(f"#{r['id']} {r['created_at'][:10]} {what}: {p['decision']} (p lower {p['p_lower']:.2f}) "
              f"[{r['status']}]  ${p.get('cost_usd', 0):.2f}")
        print(f"    {p['plan']['summary']}")
        for s in p["plan"]["steps"]:
            sh = f" {s['shares']:g} shares" if s.get("shares") else ""
            how = f" [{s['method']}: {s['method_rule']}]" if s.get("method_rule") else ""
            print(f"    - {s['action']} {s['ticker']}{sh} ({s['account_name']}){how}: {s['why']}")
        if args.id:
            print(f"    Why: {p['reasoning']}\n    Revisit if: {p['plan']['revisit_if']}\n"
                  f"    Escalated because: {'; '.join(p['reasons'])}\n    Lookups: {', '.join(p['tools_used'])}")


def cmd_trades(settings, args) -> None:
    """Trades you made (usually on a plan), and what each did for you since: the opportunity cost."""
    from . import trades

    words = list(args.words)
    action = words.pop(0) if words and words[0] in ("list", "add", "note") else "list"
    today = datetime.now(settings.tz).date().isoformat()
    with db.connect() as conn:
        if action == "add":
            prices = {}
            for w in args.price or []:
                tk, _, px = w.rpartition("=")
                prices[tk.upper()] = float(px)
            if args.plan and not args.ticker:
                plan = db.get_plan(conn, args.plan)
                if plan is None:
                    sys.exit(f"no plan #{args.plan}")
                if "" in prices:   # one bare price: fine when the plan trades one ticker
                    tickers = {s["ticker"] for s in json.loads(plan["plan"])["plan"]["steps"]}
                    if len(tickers) != 1:
                        sys.exit("this plan trades several tickers; give --price TICKER=PRICE for each")
                    prices = {tickers.pop(): prices[""]}
                try:
                    ids = trades.from_plan(conn, plan, prices, args.date or today, args.note or "")
                except ValueError as e:
                    sys.exit(str(e))
                if plan["status"] == "pending":
                    db.set_plan_status(conn, plan["id"], "approved", args.note or "acted on")
            else:
                if not (args.ticker and args.account and (args.sell or args.buy) and len(prices) == 1):
                    sys.exit("give --plan N --price P, or --ticker --account --sell|--buy SHARES --price P")
                ids = [trades.add(conn, date=args.date or today, account=args.account, ticker=args.ticker,
                                  action="sell" if args.sell else "buy", shares=args.sell or args.buy,
                                  price=next(iter(prices.values())), plan_id=args.plan, note=args.note or "")]
            print(f"Recorded trade{'s' if len(ids) > 1 else ''} #{', #'.join(map(str, ids))}. Nothing was traded.")
            return
        if action == "note":
            if len(words) < 2:
                sys.exit('usage: retire trades note N "your note"')
            try:
                trades.set_note(conn, int(words[0]), " ".join(words[1:]))
            except ValueError as e:
                sys.exit(str(e))
            print(f"Note saved on trade #{words[0]}.")
            return
    closes = _closes_for(settings, args)
    trades.mark(closes)
    rows = trades.report(settings, closes)
    if not rows:
        print("No trades recorded yet. After a trade: retire trades add --plan N --price P")
        return
    print("What each trade did for you: + means it helped, - means keeping still would have been better.")
    for r in rows:
        plan = (f" (plan #{r['plan_id']}" + (f" {r['plan_decision']}" if r["plan_decision"] else "") + ")"
                if r["plan_id"] else "")
        verb = "sold" if r["action"] == "sell" else "bought"
        print(f"\n#{r['id']} {r['date']} {r['owner']} {verb} {r['shares']:g} {r['ticker']} @ ${r['price']:,.2f}"
              f" = {fmt.money(r['amount'])}{plan}")
        if r["note"]:
            print(f"    Note: {r['note']}")
        for h in trades.HORIZONS:
            m = r["marks"].get(h)
            if m:
                print(f"    {h:>2} days ({m['date']}): ${m['close']:,.2f} ({fmt.pct(m['stock_pct'])}), "
                      f"{'kept' if r['action'] == 'sell' else 'now'} worth {fmt.money(m['value'])}, "
                      f"effect {fmt.signed_money(m['effect'])}")
            else:
                print(f"    {h:>2} days: not yet")
        if r["latest"]:
            m = r["latest"]
            print(f"    latest ({m['date']}): ${m['close']:,.2f} ({fmt.pct(m['stock_pct'])}), "
                  f"{'kept' if r['action'] == 'sell' else 'now'} worth {fmt.money(m['value'])}, "
                  f"effect {fmt.signed_money(m['effect'])}")
    print(f"\nAll trades together, at the latest close: {fmt.signed_money(trades.total_effect(rows))}")


def cmd_escalate(settings, args) -> None:
    """Run the Opus investigation on logged alerts by hand (it costs money: see `retire usage`)."""
    from . import escalate

    closes = _closes_for(settings, args)
    if args.agent_model or args.agent_provider or args.effort:
        a_cfg = dict(settings.raw.get("agent") or {})
        if args.agent_model:
            a_cfg["model"] = args.agent_model
            a_cfg["provider"] = args.agent_provider or ("anthropic" if args.agent_model.startswith("claude")
                                                        else "gemini" if args.agent_model.startswith("gemini")
                                                        else "openrouter_chat")
        elif args.agent_provider:
            a_cfg["provider"] = args.agent_provider
        if args.effort:
            a_cfg["effort"] = args.effort
        a_cfg.pop("label", None)
        settings.raw["agent"] = a_cfg
    for alert_id in args.alert:
        with db.connect() as conn:
            a = db.get_alert(conn, alert_id)
        if a is None:
            print(f"#{alert_id}: no such alert")
            continue
        reasons = ["requested by hand"]
        live = (closes.index[-1].strftime("%Y-%m-%d") == a["date"])
        res = jobs.escalate_alert(settings, alert_id, reasons, closes, dry_run=args.dry_run,
                                  mode="live" if live else "backfill", force=True)
        print(f"#{alert_id} {a['date']} {a['ticker']} {a['raw_pct']:+.1f}%: {res}")


def cmd_weekly(settings, args) -> None:
    print(json.dumps(jobs.run_weekly(settings, dry_run=args.dry_run), indent=2, default=str))


def cmd_regime(settings, args) -> None:
    from . import regime

    print(json.dumps(regime.run(settings, dry_run=args.dry_run, force_month=args.force), indent=2, default=str))


def cmd_papers(settings, args) -> None:
    """The research library the agent reads with read_paper (retire/papers.yaml, texts in data/papers/)."""
    from . import papers

    if args.action == "fetch":
        for r in papers.fetch(args.ids or None, download=not args.no_download):
            print(f"  {r['id']:34} {r['status']}")
    elif args.action == "read":
        if not args.ids:
            sys.exit("give a paper id, e.g. retire papers read daniel_moskowitz_2016 --section introduction")
        print(json.dumps(papers.read_paper(args.ids[0], args.section, args.offset), indent=2))
    else:
        for r in papers.read_paper("list")["papers"]:
            print(f"  {'text' if r['full_text'] else '    '}  {r['id']:34} {r['cite'][:90]}")


def cmd_learn(settings, args) -> None:
    from . import learn

    if not args.show:
        print(json.dumps(jobs.run_learn(settings, closes=_closes_for(settings, args) if args.db else None), indent=2))
    print(f"\n{'model':12} {'horizon':>7} {'calls':>5} {'right':>6}")
    for r in learn.scoreboard():
        print(f"{r['model']:12} {r['horizon']:6}d {r['n']:5} {r['hit_rate_pct']:5.0f}%")
    with db.connect() as conn:
        lessons = db.recent_lessons(conn, limit=args.lessons)
    if lessons:
        print("\nLatest lessons Opus wrote for itself:")
        for x in lessons:
            print(f"  {x['created_at'][:10]} {x['ticker']}: {x['text']}")


def cmd_install_schedule(settings, args) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    plist = {
        "Label": LABEL,
        "ProgramArguments": [str(ROOT / ".venv/bin/python"), "-m", "retire", "tick"],
        "WorkingDirectory": str(ROOT),
        "StartInterval": 900,
        "RunAtLoad": True,
        "StandardOutPath": str(DATA_DIR / "launchd.out.log"),
        "StandardErrorPath": str(DATA_DIR / "launchd.err.log"),
    }
    local = ROOT / "launchd" / f"{LABEL}.plist"
    local.write_bytes(plistlib.dumps(plist))
    print(f"Wrote {local}")
    # Don't backfill: the first recap should be for the month that ends after installing.
    y, m = jobs.previous_month(datetime.now(settings.tz).date())
    with db.connect() as conn:
        if not db.run_done(conn, "recap", f"{y}-{m:02d}"):
            db.record_run(conn, "recap", f"{y}-{m:02d}", "ok", "skipped: before install")
    target = Path.home() / "Library/LaunchAgents" / local.name
    if not args.load:
        print(f"To activate:  cp {local} {target} && launchctl load {target}")
        return
    target.write_bytes(local.read_bytes())
    subprocess.run(["launchctl", "unload", str(target)], capture_output=True)
    subprocess.run(["launchctl", "load", str(target)], check=True)
    print(f"Loaded {target}; runs every 15 minutes.")


def cmd_lead(settings, args) -> None:
    """The lead trader's book: watch his Discord, compare your accounts to his weights, track his baskets."""
    try:
        from .lead import book, context, perf, watch
    except ImportError:
        print("the lead trader watcher not installed (retire/lead is not in this copy).")
        return

    if args.action == "login":
        ok = watch.login(settings)
        print("Signed in; the watcher can run now." if ok else "Not signed in (timed out). Run it again.")
    elif args.action == "check":
        print(json.dumps(watch.run(settings, dry_run=args.dry_run, seed=args.seed), indent=2, default=str))
    elif args.action == "delta":
        b = book.load()
        prices = watch._prices(list(set(b["weights"]) | set(settings.tickers)))
        rows = book.book_deltas(settings, prices, b)
        print(f"the lead trader's book as of {b['as_of']} (data/lead/book.yaml); shares rounded down. Arithmetic, not advice.")
        for acct in settings.cash:
            print(f"\n{acct}")
            for r in sorted((r for r in rows if r["account"] == acct), key=lambda r: (r["delta"] is None, r["ticker"])):
                d = f"{r['delta']:+d}" if r["delta"] is not None else r["why"]
                w = "" if r["to"] is None else f"{r['to']:.2f}%"
                print(f"  {r['ticker']:6} the lead trader {w:>7}  you {r['shares_now']:>5g} sh  target {r['target'] if r['target'] is not None else '':>5}  {d}")
    elif args.action == "perf":
        print(json.dumps(perf.basket_perf(args.basket), indent=2))
    elif args.action == "context":
        print(context.context_text(settings))


def cmd_llm_log(settings, args) -> None:
    """Spend and calls from the model-call log (retire/llmlog.py)."""
    from . import decide, llmlog

    if args.backfill:
        dbs = sorted(DATA_DIR.glob("*.db"))
        n = llmlog.backfill_decisions(dbs, decide.model_configs(settings))
        print(f"imported {n} past call{'s' if n != 1 else ''} from {', '.join(p.name for p in dbs)}\n")
    if args.show:
        r = llmlog.get(args.show)
        if not r:
            sys.exit(f"no call {args.show}")
        for k in ("id", "created_at", "run_id", "command", "db", "purpose", "caller", "mode", "alert_id", "ticker",
                  "ref", "provider", "model_requested", "model", "settings", "generation_id", "stop_reason",
                  "http_status", "input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens",
                  "reasoning_tokens", "cost_usd", "cost_source", "latency_s", "ok", "error"):
            if r[k] is not None:
                print(f"{k:18} {r[k]}")
        for k in ("system_text", "prompt_text", "reasoning_text", "response_text"):
            if r[k]:
                print(f"\n----- {k[:-5]} -----\n{r[k]}")
        print(f"\n(full request and raw response: sqlite3 {llmlog._db_path()} "
              f"\"SELECT request_json, response_json FROM llm_calls WHERE id = {r['id']}\")")
        return
    if args.recent:
        print(f"{'id':>6} {'when (UTC)':16} {'purpose':9} {'model':28} {'ticker':6} {'in':>7} {'cached':>7} "
              f"{'out':>6} {'think':>6} {'cost':>8} {'secs':>6}")
        for r in llmlog.recent(args.recent, run=args.run):
            cost = "unpriced" if r["cost_source"] == "unpriced" else f"${r['cost_usd'] or 0:.4f}"
            print(f"{r['id']:6} {r['created_at'][:16].replace('T', ' '):16} {r['purpose'] or '':9} "
                  f"{(r['model'] or '')[:28]:28} {r['ticker'] or '':6} {r['input_tokens'] or 0:7,} "
                  f"{r['cached_tokens'] or 0:7,} {r['output_tokens'] or 0:6,} {r['reasoning_tokens'] or 0:6,} "
                  f"{cost:>8} {r['latency_s'] or 0:6.1f}" + ("" if r["ok"] else f"  ERROR {(r['error'] or '')[:60]}"))
        return
    days = None if args.month or args.run or not args.days else args.days
    window = args.month or (f"run {args.run}" if args.run else (f"last {days} days" if days else "all time"))
    total = llmlog.summary("provider", days=days, month=args.month, run=args.run)
    calls, cost = sum(r["calls"] for r in total), sum(r["cost_usd"] for r in total)
    print(f"Model calls, {window}: {calls:,} calls, ${cost:,.2f}"
          + (f" ({sum(r['errors'] for r in total)} failed)" if any(r["errors"] for r in total) else ""))
    for group in args.by:
        rows = llmlog.summary(group, days=days, month=args.month, run=args.run)
        if not rows:
            continue
        print(f"\n  by {group}")
        print(f"  {'':40} {'calls':>6} {'fail':>4} {'in':>9} {'cached':>9} {'out':>8} {'thinking':>8} "
              f"{'cost':>9} {'per call':>8} {'secs':>5}")
        for r in rows:
            label = str(r["k"] if r["k"] is not None else "(none)")[:40]
            per = r["cost_usd"] / r["calls"] if r["calls"] else 0
            cost = f"${r['cost_usd']:,.2f}" + ("*" if r["unpriced"] else " ")
            print(f"  {label:40} {r['calls']:6,} {r['errors'] or 0:4} {r['input_tokens']:9,} {r['cached_tokens']:9,} "
                  f"{r['output_tokens']:8,} {r['reasoning_tokens']:8,} {cost:>9} {'$%.4f' % per:>8} "
                  f"{r['latency_s'] or 0:5.1f}")
    if any(r["unpriced"] for r in total):
        print("\n  * some calls have no price (add the model to llm_pricing in config.yaml); their tokens are counted")
    print(f"\nLog: {llmlog.LOG_DIR} (SQLite llm_log.db + monthly JSONL). One call in full: retire llm-log --show ID")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="retire", description="Retirement portfolio monitor")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--db", help="use another database, e.g. data/eval.db from `retire evalset`")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="print current positions and values")
    c = sub.add_parser("check", help="run the swing check now")
    c.add_argument("--dry-run", action="store_true", help="write emails to out/ instead of sending")
    c.add_argument("--force", nargs="*", metavar="TICKER", help="triage these tickers even if not flagged")
    c.add_argument("--ignore-closed", action="store_true", help="run even if the market is closed today")
    r = sub.add_parser("recap", help="send the monthly recap (default: previous month)")
    r.add_argument("--month", help="YYYY-MM")
    r.add_argument("--dry-run", action="store_true")
    sub.add_parser("tick", help="run whatever is due (called by launchd)")
    t = sub.add_parser("test-email", help="send a test email to EMAIL_TO")
    t.add_argument("--dry-run", action="store_true")
    b = sub.add_parser("bench", help="benchmark local models on the triage task")
    b.add_argument("models", nargs="*", help="model names, or base_url@model to compare backends")
    b.add_argument("--runs", type=int, default=3)
    pr = sub.add_parser("prices", help="store daily open/close prices for backtesting")
    pr.add_argument("--start", default="2026-09-30", help="first date (default: project start 2026-09-30)")
    pr.add_argument("--csv", action="store_true", help="also write data/prices_ohlc.csv")
    rk = sub.add_parser("risk", help="volatility, beta, VaR and drawdown for the portfolio")
    rk.add_argument("--lookback", type=int, default=252, help="trading days (default 252 = 1 year)")
    rk.add_argument("--as-of", help="YYYY-MM-DD (default: latest)")
    rk.add_argument("--level", type=float, default=0.95, help="VaR confidence (0.95 or 0.99)")
    rk.add_argument("--json", action="store_true")
    dc = sub.add_parser("decide", help="ask Opus, Gemini Neon and Jev for SELL/HOLD on alerts (default: all)")
    dc.add_argument("--alert", type=int, nargs="*", help="alert ids (default: every alert)")
    dc.add_argument("--models", nargs="*", help="subset of: opus gemini_neon jev")
    dc.add_argument("--redo", action="store_true", help="ask again even if already answered")
    dc.add_argument("--show", action="store_true", help="print logged decisions instead of asking")
    bt = sub.add_parser("backtest", help="score logged decisions against later prices and rank the models")
    bt.add_argument("--all", action="store_true", help="include alerts not every model answered")
    bt.add_argument("--no-update", action="store_true", help="don't refresh prices first")
    ev = sub.add_parser("evalset", help="build a test database of every past big move (for prompt comparisons)")
    ev.add_argument("--out", default=str(DATA_DIR / "eval.db"))
    ev.add_argument("--start", default="2025-03-01")
    ev.add_argument("--limit", type=int, help="cap the number of cases (spread evenly over time)")
    us = sub.add_parser("usage", help="Opus API usage and cost")
    us.add_argument("--days", type=int, help="only the last N days")
    us.add_argument("--month", help="YYYY-MM")
    lg = sub.add_parser("llm-log", help="every model call: spend by model and purpose, recent calls, one call in full")
    lg.add_argument("--days", type=int, help="only the last N days (default: 30; 0 = all time)", default=30)
    lg.add_argument("--month", help="YYYY-MM")
    lg.add_argument("--run", help="one run id (see --by run)")
    lg.add_argument("--by", choices=["model", "purpose", "provider", "run", "day", "db"], nargs="+",
                    default=["model", "purpose"], help="how to group the totals")
    lg.add_argument("--recent", type=int, metavar="N", help="list the last N calls")
    lg.add_argument("--show", type=int, metavar="ID", help="print one call in full: prompt, reasoning, answer")
    lg.add_argument("--backfill", action="store_true",
                    help="import past SELL/HOLD calls saved in data/*.db (prompts and responses) into the log")
    pl = sub.add_parser("plans", help="Opus's proposed plans; approve or reject them (nothing is traded)")
    pl.add_argument("words", nargs="*", metavar="[approve|reject] [N]",
                    help="nothing = pending plans; N = one plan in full; approve N / reject N = record your answer")
    pl.add_argument("--all", action="store_true", help="include approved and rejected plans")
    pl.add_argument("--note", help="why (saved with your answer)")
    td = sub.add_parser("trades", help="trades you made on a plan and their opportunity cost since (nothing is traded)")
    td.add_argument("words", nargs="*", metavar="[add|note N TEXT]",
                    help="nothing = every trade with what it did for you at 5, 20, 60 days and now; "
                         "add = record one; note N TEXT = set a trade's note")
    td.add_argument("--plan", type=int, help="add: the plan you acted on (alone: records all its steps)")
    td.add_argument("--price", action="append", metavar="[TICKER=]PRICE", help="add: fill price per share")
    td.add_argument("--date", help="add: trade date YYYY-MM-DD (default: today)")
    td.add_argument("--ticker", help="add: one trade by hand")
    td.add_argument("--account", help="add: account id from portfolio.yaml, e.g. owner_a")
    td.add_argument("--sell", type=float, metavar="SHARES")
    td.add_argument("--buy", type=float, metavar="SHARES")
    td.add_argument("--note", help="add: why, or anything to remember")
    es = sub.add_parser("escalate", help="have Opus investigate logged alerts with its tools (costs money)")
    es.add_argument("--alert", type=int, nargs="+", required=True)
    es.add_argument("--dry-run", action="store_true", help="write the plan email to out/ instead of sending")
    es.add_argument("--agent-model", help="run this model instead of config agent.model, e.g. openai/gpt-6.3-astra")
    es.add_argument("--agent-provider", choices=["anthropic", "gemini", "openrouter_chat"],
                    help="its provider (default: anthropic for claude-*, gemini for gemini-*, else openrouter_chat)")
    es.add_argument("--effort", help="reasoning effort for this run (low, medium, high)")
    wr = sub.add_parser("weekly", help="run the weekly risk review now")
    wr.add_argument("--dry-run", action="store_true")
    rg = sub.add_parser("regime", help="market regime (monthly) and 50-day buy-back signals; emails")
    rg.add_argument("--dry-run", action="store_true", help="write the emails to out/ instead of sending")
    rg.add_argument("--force", action="store_true", help="send the monthly regime email even if already sent")
    pp = sub.add_parser("papers", help="the research library Opus can read (list, fetch, read)")
    pp.add_argument("action", choices=["list", "fetch", "read"], nargs="?", default="list",
                    help="list = papers and which have full text; fetch = download free copies and extract text "
                         "(save SSRN PDFs by hand as data/papers/pdf/<id>.pdf first); read = what the agent sees")
    pp.add_argument("ids", nargs="*", help="paper ids (default: all)")
    pp.add_argument("--section", help="read: a section title")
    pp.add_argument("--offset", type=int, default=0, help="read: characters into the section")
    pp.add_argument("--no-download", action="store_true", help="fetch: only extract PDFs already on disk")
    ln = sub.add_parser("learn", help="score past calls at 5 and 20 days and write Opus's lessons")
    ln.add_argument("--show", action="store_true", help="only print the scoreboard and lessons")
    ln.add_argument("--lessons", type=int, default=10)
    for name in ("lead", "leadwatch"):   # leadwatch: the original name, kept so old notes still work
        fw = sub.add_parser(name, help="the lead trader's book: Discord watcher, share deltas to his weights, basket performance")
        fw.add_argument("action", choices=["check", "login", "delta", "perf", "context"], nargs="?", default="check",
                        help="check = read his Discord now; login = sign in to Discord yourself; delta = your shares "
                             "vs his weights; perf = basket performance; context = what Opus is told about him")
        fw.add_argument("--dry-run", action="store_true", help="check: write the email to out/ instead of sending")
        fw.add_argument("--seed", action="store_true", help="check: record current messages without emailing")
        fw.add_argument("--basket", default="phase3", help="perf: which basket in data/lead/book.yaml")
    i = sub.add_parser("install-schedule", help="write (and optionally load) the launchd job")
    i.add_argument("--load", action="store_true")

    args = p.parse_args(argv)
    _setup_logging(args.verbose)
    settings = load_settings()
    from . import llmlog, usage
    usage.configure(settings.raw)
    llmlog.configure(settings.raw)
    if args.db:
        db.DB_PATH = Path(args.db).resolve()
    llmlog.set_run(" ".join(["retire", *(argv if argv is not None else sys.argv[1:])])[len("retire "):],
                   db_name=Path(db.DB_PATH).name)
    {"status": cmd_status, "check": cmd_check, "recap": cmd_recap, "tick": cmd_tick, "test-email": cmd_test_email,
     "bench": cmd_bench, "install-schedule": cmd_install_schedule, "prices": cmd_prices, "risk": cmd_risk,
     "decide": cmd_decide, "backtest": cmd_backtest, "evalset": cmd_evalset, "usage": cmd_usage, "llm-log": cmd_llm_log, "plans": cmd_plans, "trades": cmd_trades,
     "escalate": cmd_escalate, "weekly": cmd_weekly, "learn": cmd_learn, "regime": cmd_regime,
     "lead": cmd_lead, "leadwatch": cmd_lead, "papers": cmd_papers}[args.cmd](settings, args)
