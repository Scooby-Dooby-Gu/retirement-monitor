"""Command line: python -m retire <command>"""
from __future__ import annotations

import argparse
import json
import logging
import plistlib
import subprocess
import sys
from datetime import datetime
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
    """Called every 15 minutes by launchd. Runs whatever is due (retire/scheduler.py)."""
    from . import scheduler
    scheduler.tick(settings)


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
                result, meta = llm.structured(cfg, triage.system_prompt(), prompt, triage.Triage, check=triage._check(items), purpose="bench")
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
    print(f"Next: python -m retire --db {out} decide --models opus jev astra\n"
          f"      python -m retire --db {out} backtest --no-update")


def _test_db_only(args, what: str) -> None:
    from .config import DB_PATH as LIVE_DB
    if not args.db or Path(args.db).resolve() == Path(LIVE_DB).resolve():
        raise SystemExit(f"{what} writes to the database: run it on a test database, e.g. retire --db data/evalset.db ...")


def cmd_evalset_news(settings, args) -> None:
    from . import evalset
    _test_db_only(args, "evalset-news")
    print(json.dumps(evalset.add_news(settings, redo=args.redo, limit=args.limit), indent=2))


def cmd_evalset_key(settings, args) -> None:
    from . import evalset
    print(json.dumps(evalset.answer_key(settings, Path(args.out)), indent=2))


def cmd_backtest(settings, args) -> None:
    from . import analytics, backtest

    if not (args.no_update or args.db):
        analytics.update_prices(settings.tickers + ["SPY"])
    rows = backtest.evaluate(settings)
    if not rows:
        print("Nothing to score yet: run `retire prices` and `retire decide` first.")
        return
    horizons = backtest.horizons_for(settings) + ([] if args.db else ["latest"])
    _print_risk_scorecard(settings, backtest, rows)
    print("\n" + "=" * 20 + " SECONDARY: hit rate and dollars vs holding (the agent is a risk manager, not a "
          "P&L trader) " + "=" * 20)
    for rel in (False, True):
        print("\n" + ("=" * 20) + (" VERSUS THE S&P 500 (did the stock lag SPY?) " if rel else
                                     " ANY LOSS (was the stock lower?) ") + "=" * 20)
        _print_backtest(backtest, rows, horizons, args, rel)
    _print_cutoff_split(settings, backtest, rows)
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


def _cutoff_cfg(settings, backtest) -> tuple[dict, int, list[int]]:
    """(knowledge cutoffs, grey months, horizons from the primary one on) from config `backtest`."""
    bc = settings.raw.get("backtest") or {}
    return (bc.get("knowledge_cutoffs") or {}, int(bc.get("grey_months", 1)),
            [h for h in backtest.horizons_for(settings) if h >= backtest.PRIMARY])


def _print_risk_scorecard(settings, backtest, rows) -> None:
    """The main view: each model as a risk manager on its clean (after-cutoff) alerts, next to the baselines."""
    cutoffs, grey, hs = _cutoff_cfg(settings, backtest)
    print("=" * 20 + " RISK SCORECARD (main view): clean alerts only, after each model's training cutoff " + "=" * 20)
    print(f"big drops = alerts followed by a fall of {backtest.BIG_DROP_PCT:.0f}% or more (peak to trough) in the "
          "window; protected = share of those where it sold or trimmed, and the share of that drawdown (in dollars) "
          "avoided. False alarms = sales of stocks that ended higher, with the upside given up. Max DD = the "
          "holding's average worst fall, held vs with the call. Worst 10 = the 10 worst alerts' loss, held vs with "
          "the call. Top/sector = average change in the largest-holding and sector weight from its sales.")
    for h in hs:
        cards = backtest.clean_scorecards(rows, h, cutoffs, grey)
        if not cards:
            continue
        print(f"\n{h} trading days")
        for m, cs in cards:
            print(f"  {m} (n={cs[0]['n']} clean alerts)")
            for c in cs:
                pct = lambda x: "-" if x is None else f"{x:.0f}%"
                pp = lambda x: "-" if x is None else f"{x:+.1f}pp"
                print(f"    {c['model']:18} acts {c['actions_per_alert']:4.0%} | big drops {c['big_drops']:2}: "
                      f"acted on {c['big_drops_acted']:2}, avoided {pct(c['big_drop_avoided_pct']):>4} "
                      f"({fmt.signed_money(c['big_drop_avoided_usd'])}) | false alarms {c['false_alarms']:2}: "
                      f"gave up {pct(c['false_alarm_upside_pct']):>4} ({fmt.signed_money(-c['false_alarm_usd'])}) | "
                      f"max DD {c['dd_hold_pct']:.1f}% -> {c['dd_with_pct']:.1f}% | worst 10 "
                      f"{fmt.signed_money(c['tail_hold_usd'])} -> {fmt.signed_money(c['tail_with_usd'])} | top "
                      f"{pp(c['top_weight_change_pp'])}, sector {pp(c['sector_change_pp'])}, caps fixed "
                      f"{c['caps_fixed']}/{c['caps_breached']}")


def _print_cutoff_split(settings, backtest, rows) -> None:
    """Each model before / around / after its training cutoff, at 20 / 60 / 120 trading days, next to the
    baselines on the same alerts: hit rate (model vs always hold vs always sell) and dollars vs doing nothing."""
    cutoffs, grey, hs = _cutoff_cfg(settings, backtest)
    if not cutoffs:
        return
    print("\n" + "=" * 20 + " LOOK-AHEAD CHECK: before / grey / after each model's training cutoff " + "=" * 20)
    print("A model may remember how alerts before its cutoff turned out; only 'after' is a clean test. Per horizon "
          "(trading days): n alerts, hit rate model/hold/sell, dollars vs doing nothing for model | always sell | "
          "sell drops | momentum.")
    for rel in (False, True):
        tables = {h: {(x["model"], x["period"]): x for x in
                      backtest.cutoff_split(rows, h, cutoffs, relative=rel, grey_months=grey)} for h in hs}
        keys = list(dict.fromkeys(k for t in tables.values() for k in t))
        if not keys:
            continue
        print(f"\n{'versus the S&P 500' if rel else 'any loss'}")
        for model, per in keys:
            cells = []
            for h in hs:
                x = tables[h].get((model, per))
                if not x or not x["n"]:
                    cells.append(f"{h}d: -")
                    continue
                b = x["baselines"]
                hit = lambda k: f"{b[k]['hit_rate_pct']:.0f}" if k in b else "-"
                usd = " | ".join(fmt.signed_money(b[k]["value_added_usd"]) if k in b else "-"
                                 for k in ("always SELL", "sell drops", "momentum"))
                cells.append(f"{h}d n={x['n']} {x['hit_rate_pct']:.0f}/{hit('always HOLD')}/{hit('always SELL')}% "
                             f"{fmt.signed_money(x['value_added_usd'])} ({usd})")
            if any(" n=" in c for c in cells):
                print(f"  {model:18} {per:6} " + "   ".join(cells))


def cmd_agent_backtest(settings, args) -> None:
    """The Gemini agent on past alerts in a test database, through the Batch API (half price), under a budget."""
    from . import batch
    _test_db_only(args, "agent-backtest")
    closes = _closes_for(settings, args)
    if args.seed_regime:
        print(f"regime months written: {batch.seed_regime(settings, closes)}")
    spent = 0.0
    for arm in args.arms:
        res = batch.agent_backtest(settings, args.alert, closes, arm=arm, budget_usd=args.budget - spent)
        spent += res["spent_usd"]
        print(json.dumps(res, indent=1, default=str))
    print(f"batch spend: ${spent:.2f} of ${args.budget:.2f}. Score: retire --db {args.db} backtest --no-update")


def cmd_traces(settings, args) -> None:
    """Agent runs in Phoenix. New runs are sent automatically while Phoenix is running."""
    from . import tracing

    c = tracing.cfg(settings)
    if not tracing._up(c["endpoint"]):
        sys.exit(f"Phoenix is not running at {c['endpoint']}. Start it with: "
                 "PHOENIX_WORKING_DIR=~/.phoenix ~/.phoenix/venv/bin/phoenix serve")
    if args.plan:
        ok = tracing.export(settings, args.plan, force=True)
        print(f"plan {args.plan}: {'sent' if ok else 'not sent (no logged turns, see the log)'}")
    elif args.backfill:
        sent = tracing.backfill(settings)
        print(f"sent {len(sent)} plan{'s' if len(sent) != 1 else ''}: {', '.join(map(str, sent)) or 'none'}")
    print(f"open {c['endpoint']} (project {c['project']})")


def cmd_usage(settings, args) -> None:
    """Paid model usage and cost (every provider): totals, by purpose, by month. From the model-call log."""
    from . import escalate, usage

    t = usage.totals(days=args.days, month=args.month)
    window = f"{args.month}" if args.month else (f"last {args.days} days" if args.days else "all time")
    print(f"Paid model usage, {window}: {t['calls']} calls, ${t['cost_usd']:,.2f}")
    print(f"  tokens: {t['input_tokens']:,} input, {t['cache_write_tokens']:,} cache write, "
          f"{t['cache_read_tokens']:,} cache read, {t['output_tokens']:,} output (incl. thinking)")
    if t["by_purpose"]:
        print(f"\n  {'purpose':16} {'calls':>5} {'tokens in':>10} {'out':>8} {'cost':>9}")
        for k, v in sorted(t["by_purpose"].items()):
            print(f"  {k:16} {v['calls']:5} {v['input_tokens']:10,} {v['output_tokens']:8,} {'$%.2f' % v['cost_usd']:>9}")
    if t["agent_runs"]:
        print(f"\n  {t['agent_runs']} agent investigation{'s' if t['agent_runs'] != 1 else ''}, "
              f"${t['by_purpose']['agent']['cost_usd'] / t['agent_runs']:.2f} each on average")
    if not args.month and not args.days:
        months = usage.by_month()
        if months:
            print("\n  by month: " + ", ".join(f"{r['m']} ${r['c']:.2f} ({r['n']})" for r in months))
    c = escalate.cfg(settings)
    print(f"\nMonth to date ${usage.month_to_date_usd():,.2f} of the ${c['monthly_budget_usd']:,.2f} monthly budget "
          f"(config.yaml escalation.monthly_budget_usd). Details by model: retire llm-log. "
          f"Calls from before the log existed: retire llm-log --backfill.")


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
            from . import broker
            if args.action == "approve" and broker.cfg(settings)["enabled"]:
                conn.commit()
                _approve_orders(settings, conn, args.id)
                return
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


def _approve_orders(settings, conn, plan_id: int, ask=input) -> None:
    """After approval: run every guard per account without sending, show the orders, ask for each order's share
    count (up to the plan's; 0 or Enter skips it), then send through the gate (retire/broker.py)."""
    from . import broker

    c = broker.cfg(settings)
    try:
        brk = broker.get_broker(settings)
    except broker.NotConfigured as exc:
        print(f"Plan #{plan_id} approved. No order sent: {exc}")
        return
    plan = db.get_plan(conn, plan_id)
    accounts = broker.accounts_in_plan(plan)
    if not accounts:
        print(f"Plan #{plan_id} approved. It has no sell or buy steps with shares; nothing to send.")
        return
    owners = settings.owners
    print(f"Plan #{plan_id} approved. Broker mode: {c['mode']}. Checking each order (nothing sent yet):")
    ready = []
    for acct in accounts:
        for r in broker.place_order(conn, settings, brk, plan_id, acct, confirmed=True, send=False):
            o = r.get("order") or {}
            if r["outcome"] == "refused":
                print(f"  REFUSED {acct} {r['ticker'] or ''}: {r['failed_check']}: {r['detail']}")
                continue
            est = r["preview"].get("estimated_proceeds")
            print(f"  {acct:<10} {o['side'].upper()} {o['shares']} {o['ticker']} {o['order_type']} {o['limit_price']:.2f} "
                  f"{o['duration']}  est. ${est:,.2f}")
            for w in r.get("warnings") or []:
                print(f"             ! {w}")
            ready.append(o)
    if not ready:
        print("No order passed the checks; nothing sent.")
        return
    if c["mode"] == "preview":
        print("Mode is preview: nothing is sent.")
        return
    want: dict[str, dict[str, int]] = {}
    for o in ready:
        typed = ask(f"Shares for {owners.get(o['account'], o['account'])} {o['ticker']} (up to {o['shares']}; "
                    "0 or Enter skips): ").strip() or "0"
        if not typed.isdigit() or int(typed) > o["shares"]:
            print(f"Not confirmed ({typed!r} is not a number from 0 to {o['shares']}); nothing sent.")
            return
        want.setdefault(o["account"], {})[o["ticker"]] = int(typed)
    if not any(n for d in want.values() for n in d.values()):
        print("Not confirmed (0 shares everywhere); nothing sent.")
        return
    for acct, counts in want.items():
        for t, n in counts.items():
            if not n:
                print(f"  SKIPPED {acct} {t}")
        if not any(counts.values()):
            continue
        for r in broker.place_order(conn, settings, brk, plan_id, acct, confirmed=True, shares=counts):
            what = f"{acct} {r['ticker'] or ''}"
            if r["outcome"] == "sent":
                print(f"  SENT {what}: {r['order']['shares']} shares, order #{r['order_id']} ({r['broker_id']}), "
                      f"{r['status']}")
            else:
                print(f"  {r['outcome'].upper()} {what}: {r.get('failed_check') or ''} {r.get('detail') or ''}")
        conn.commit()


def cmd_approvals(settings, args) -> None:
    """Approving plans by email (retire/approvals.py): setup = make the authenticator secret; check = one poll."""
    from . import approvals

    if args.action == "setup":
        path = approvals.setup(rotate=args.rotate)
        print(f"APPROVAL_TOTP_SECRET written to .env (not shown). Open {path} on this Mac, add it to your "
              "authenticator app, then delete the file.")
        return
    out = approvals.check(settings, force=args.action == "check" and not args.quiet)
    if not args.quiet or out.get("accepted") or out.get("rejected"):
        print(json.dumps(out, indent=2, default=str))


def cmd_orders(settings, args) -> None:
    """Orders sent for approved plans (retire/broker.py); sync = update open ones from the broker."""
    from . import broker

    with db.connect() as conn:
        broker.ensure_schema(conn)
        if args.action == "sync":
            for oid, st in broker.sync(conn, broker.get_broker(settings), settings):
                print(f"order #{oid}: {st}")
        rows = conn.execute("SELECT * FROM orders ORDER BY id DESC LIMIT ?", (args.limit,)).fetchall()
        refused = conn.execute("SELECT * FROM order_audit WHERE outcome = 'refused' ORDER BY id DESC LIMIT ?",
                               (args.limit,)).fetchall()
    if not rows:
        print("No orders sent.")
    for o in rows:
        fill = f", filled {o['filled']} at {o['avg_price']:.2f}" if o["filled"] else ""
        print(f"#{o['id']} {o['created_at'][:16]} [{o['mode']}] plan #{o['plan_id']} {o['account']} {o['side']} "
              f"{o['shares']} {o['ticker']} {o['order_type']} {o['limit_price']:.2f} {o['duration']}: "
              f"{o['status']}{fill}{' - ' + o['detail'] if o['detail'] else ''}")
    if refused:
        print("Recent refusals:")
        for a in refused:
            check = next((c for c in json.loads(a["checks"]) if not c["ok"]), {})
            print(f"  {a['created_at'][:16]} plan #{a['plan_id']} {a['account'] or ''} {a['ticker'] or ''}: "
                  f"{a['failed_check']}: {check.get('detail', '')}")


def cmd_trades(settings, args) -> None:
    """Trades you made (usually on a plan), and what each did for you since: the opportunity cost."""
    from . import trades

    words = list(args.words)
    action = words.pop(0) if words and words[0] in ("list", "add", "note", "paper") else "list"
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
    added = trades.paper_backfill(settings.tz, closes)
    if action == "paper":
        print(f"Added {len(added)} paper trade{'' if len(added) == 1 else 's'} for plans that had none.")
    trades.mark(closes)
    real = trades.report(settings, closes, kind="real")
    paper = trades.by_plan(trades.report(settings, closes, kind="paper"))
    if not real and not paper:
        print("No trades or plans yet. After a trade: retire trades add --plan N --price P")
        return

    print("+ means the trade helped against doing nothing; - means doing nothing would have been better.")
    print("\nYOUR TRADES (your fills)")
    if not real:
        print("  None recorded yet. After a trade: retire trades add --plan N --price P")
    for r in real:
        plan = (f" (plan #{r['plan_id']}" + (f" {r['plan_decision']}" if r["plan_decision"] else "") + ")"
                if r["plan_id"] else "")
        verb = "sold" if r["action"] == "sell" else "bought"
        print(f"\n#{r['id']} {r['date']} {r['owner']} {verb} {r['shares']:g} {r['ticker']} @ ${r['price']:,.2f}"
              f" = {fmt.money(r['amount'])}{plan}")
        if r["note"]:
            print(f"    Note: {r['note']}")
        for label, m in [(f"{h:>2} days", r["marks"].get(h)) for h in trades.HORIZONS] + [("latest", r["latest"])]:
            if m:
                print(f"    {label} ({m['date']}): ${m['close']:,.2f} ({fmt.pct(m['stock_pct'])}), "
                      f"{'kept' if r['action'] == 'sell' else 'now'} worth {fmt.money(m['value'])}, "
                      f"effect {fmt.signed_money(m['effect'])}")
            elif label != "latest":
                print(f"    {label}: not yet")
    if real:
        print(f"\nYour trades together, at the latest close: {fmt.signed_money(trades.total_effect(real))}")

    print("\nEVERY AGENT PLAN ON PAPER (as if followed at the price when proposed, whether or not you did)")
    if not paper:
        print("  No plans with sell or buy steps yet.")
    for g in paper:
        verb = "sell" if g["action"] == "sell" else "buy"
        status = {"approved": "you acted", "rejected": "you passed", "pending": "no answer yet"}.get(
            g["plan_status"] or "", g["plan_status"] or "")
        latest = (f", now {fmt.signed_money(g['latest']['effect'])} (stock {fmt.pct(g['latest']['stock_pct'])})"
                  if g["latest"] else "")
        print(f"  #{g['plan_id']} {g['date']} {g['agent']} {g['plan_decision'] or ''}: {verb} {g['shares']:g} "
              f"{g['ticker']} @ ${g['price']:,.2f} [{status}]  " + ", ".join(
                  f"{h}d {fmt.signed_money(g['marks'][h]['effect'])}" if g["marks"].get(h) else f"{h}d –"
                  for h in trades.HORIZONS) + latest)
    if paper:
        sc = trades.scorecard(paper)
        print("\n  Scorecard vs doing nothing:")
        for h in (*trades.HORIZONS, "latest"):
            c = sc[h]
            label = f"{h} days" if h != "latest" else "latest"
            print(f"    {label:>8}: " + (f"{c['helped']} of {c['n']} plans helped, total {fmt.signed_money(c['effect'])}"
                                         if c["n"] else "no plan has got this far yet"))


def cmd_snapshots(settings, args) -> None:
    """The nightly record of what each account held, and deposits, withdrawals and income."""
    from . import snapshots

    if args.action == "flow":
        if not (args.account and args.kind and args.amount):
            sys.exit("give --account, --kind and --amount")
        if args.account not in settings.cash:
            sys.exit(f"no account {args.account} in portfolio.yaml")
        with db.connect() as conn:
            try:
                i = snapshots.add_flow(conn, date=args.date or datetime.now(settings.tz).date().isoformat(),
                                       account=args.account, kind=args.kind, amount=args.amount, note=args.note or "")
            except ValueError as e:
                sys.exit(str(e))
        print(f"Recorded {args.kind} #{i}. Update cash in portfolio.yaml too, if you haven't.")
        return
    with db.connect() as conn:
        rows, odd = snapshots.report(conn), snapshots.check(conn)
    if not rows:
        print("No snapshots yet. The first is taken after the close, once snapshots.enabled is on in config.yaml.")
        return
    accounts = sorted({a for r in rows for a in r["accounts"]})
    print(f"{'date':10} " + " ".join(f"{a:>12}" for a in accounts) + f" {'total':>12} {'of it cash':>12} {'S&P (SPY)':>10}")
    for r in rows:
        values = [r["accounts"].get(a, {}).get("total_value") for a in accounts]
        print(f"{r['date']:10} " + " ".join(f"{fmt.money(v) if v is not None else '':>12}" for v in values)
              + f" {fmt.money(r['total']):>12} {fmt.money(sum(a['cash'] for a in r['accounts'].values())):>12}"
              + f" {r['spy_close']:>10,.2f}")
    if odd:
        print("\nChanges with no recorded trade, deposit, withdrawal or income:")
        for line in odd:
            print(f"  {line}")


def cmd_escalate(settings, args) -> None:
    """Run the Opus investigation on logged alerts by hand (it costs money: see `retire usage`)."""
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


def cmd_breadth(settings, args) -> None:
    """Own S&P 500 breadth from Massive (retire/breadth_build.py): build = fetch missing days, rebuild,
    cross-check with the GitHub set; compare = the full comparison, printed."""
    from . import breadth_build

    if args.action == "build":
        print(json.dumps(breadth_build.update(settings, history_days=args.days), indent=2, default=str))
    else:
        import importlib
        importlib.import_module("research.breadth_compare").compare()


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
    # Email approvals: a light poll every minute; it exits at once unless email approvals are on and a plan waits.
    poll = plist | {"Label": LABEL + ".approvals", "StartInterval": 60, "RunAtLoad": False,
                    "ProgramArguments": [str(ROOT / ".venv/bin/python"), "-m", "retire", "approvals", "check",
                                         "--quiet"]}
    local_poll = ROOT / "launchd" / f"{LABEL}.approvals.plist"
    local_poll.write_bytes(plistlib.dumps(poll))
    print(f"Wrote {local_poll}")
    # Don't backfill: the first recap should be for the month that ends after installing.
    y, m = jobs.previous_month(datetime.now(settings.tz).date())
    with db.connect() as conn:
        if not db.run_done(conn, "recap", f"{y}-{m:02d}"):
            db.record_run(conn, "recap", f"{y}-{m:02d}", "ok", "skipped: before install")
    target = Path.home() / "Library/LaunchAgents" / local.name
    if not args.load:
        print(f"To activate:  cp {local} {local_poll} ~/Library/LaunchAgents/ && launchctl load {target} "
              f"&& launchctl load {target.with_name(local_poll.name)}")
        return
    for src in (local, local_poll):
        dst = Path.home() / "Library/LaunchAgents" / src.name
        dst.write_bytes(src.read_bytes())
        subprocess.run(["launchctl", "unload", str(dst)], capture_output=True)
        subprocess.run(["launchctl", "load", str(dst)], check=True)
    print(f"Loaded {target} (every 15 minutes) and the approvals poll (every minute).")


def cmd_lead(settings, args) -> None:
    """The lead trader's book: watch their Discord posts, compare your accounts to their weights, track baskets."""
    try:
        from .lead import book, context, perf, watch
        from .lead import cfg as lead_cfg
    except ImportError:
        print("Lead watcher not installed (retire/lead is not in this copy).")
        return

    if args.action == "login":
        ok = watch.login(settings)
        print("Signed in; the watcher can run now." if ok else "Not signed in (timed out). Run it again.")
    elif args.action == "check":
        print(json.dumps(watch.run(settings, dry_run=args.dry_run, seed=args.seed), indent=2, default=str))
    elif args.action == "delta":
        b = book.load()
        prices = market.latest_prices(list(set(b["weights"]) | set(settings.tickers)))
        rows = book.book_deltas(settings, prices, b)
        name = lead_cfg(settings)["display_name"]
        print(f"{name}'s book as of {b['as_of']} (data/lead/book.yaml); shares rounded down. Arithmetic, not advice.")
        for acct in settings.cash:
            print(f"\n{acct}")
            for r in sorted((r for r in rows if r["account"] == acct), key=lambda r: (r["delta"] is None, r["ticker"])):
                d = f"{r['delta']:+d}" if r["delta"] is not None else r["why"]
                w = "" if r["to"] is None else f"{r['to']:.2f}%"
                print(f"  {r['ticker']:6} {name} {w:>7}  you {r['shares_now']:>5g} sh  target {r['target'] if r['target'] is not None else '':>5}  {d}")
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
        n += llmlog.backfill_api_usage([p for p in dbs if p.name == "retire.db"])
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
    en = sub.add_parser("evalset-news", help="add the news known at each case's time to a test db (--db), triaged locally")
    en.add_argument("--redo", action="store_true")
    en.add_argument("--limit", type=int, help="only this many cases (to try it)")
    ek = sub.add_parser("evalset-key", help="the answer key of a test db (--db): later returns, dev/test split")
    ek.add_argument("--out", default=str(DATA_DIR / "evalset" / "cases.csv"))
    us = sub.add_parser("usage", help="paid model usage and cost against the monthly budget")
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
                    help="import past SELL/HOLD calls saved in data/*.db (prompts and responses), and older agent and "
                         "lesson costs from retire.db, into the log")
    pl = sub.add_parser("plans", help="Opus's proposed plans; approve or reject them (nothing is traded)")
    pl.add_argument("words", nargs="*", metavar="[approve|reject] [N]",
                    help="nothing = pending plans; N = one plan in full; approve N / reject N = record your answer")
    pl.add_argument("--all", action="store_true", help="include approved and rejected plans")
    pl.add_argument("--note", help="why (saved with your answer)")
    td = sub.add_parser("trades", help="your trades and every agent plan on paper, against doing nothing (nothing is traded)")
    td.add_argument("words", nargs="*", metavar="[add|note N TEXT|paper]",
                    help="nothing = your trades and every agent plan on paper, each against doing nothing at "
                         "5, 20, 60 days and now; add = record one of yours; note N TEXT = set a trade's note; "
                         "paper = paper-track any plan that has none (also done daily)")
    td.add_argument("--plan", type=int, help="add: the plan you acted on (alone: records all its steps)")
    td.add_argument("--price", action="append", metavar="[TICKER=]PRICE", help="add: fill price per share")
    td.add_argument("--date", help="add: trade date YYYY-MM-DD (default: today)")
    td.add_argument("--ticker", help="add: one trade by hand")
    td.add_argument("--account", help="add: account id from portfolio.yaml, e.g. owner_a")
    td.add_argument("--sell", type=float, metavar="SHARES")
    td.add_argument("--buy", type=float, metavar="SHARES")
    td.add_argument("--note", help="add: why, or anything to remember")
    sn = sub.add_parser("snapshots", help="what each account held at each close; record deposits and withdrawals")
    sn.add_argument("action", nargs="?", choices=["list", "flow"], default="list",
                    help="list (default) = every nightly snapshot; flow = record money that moved without a trade")
    sn.add_argument("--account", help="flow: account id from portfolio.yaml, e.g. owner_a")
    sn.add_argument("--kind", choices=["deposit", "withdrawal", "income"], help="flow: income = dividends, interest")
    sn.add_argument("--amount", type=float, help="flow: dollars, always positive")
    sn.add_argument("--date", help="flow: YYYY-MM-DD (default: today)")
    sn.add_argument("--note", help="flow: anything to remember")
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
    ap = sub.add_parser("approvals", help="approve plans by email: setup (authenticator) or check (one poll)")
    ap.add_argument("action", choices=["check", "setup"], nargs="?", default="check")
    ap.add_argument("--quiet", action="store_true", help="check: only when something is pending; print only results")
    ap.add_argument("--rotate", action="store_true", help="setup: replace an existing secret")
    od = sub.add_parser("orders", help="orders sent for approved plans (broker: block in config.yaml)")
    od.add_argument("action", choices=["list", "sync"], nargs="?", default="list")
    od.add_argument("--limit", type=int, default=20)
    bb = sub.add_parser("breadth", help="own S&P 500 breadth from Massive: build (nightly job) or compare "
                                        "with the GitHub set")
    bb.add_argument("action", choices=["build", "compare"], nargs="?", default="build")
    bb.add_argument("--days", type=int, default=729, help="build: calendar days back to fill (free plan: ~2 years)")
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
    fw = sub.add_parser("lead", help="the lead trader's book: Discord watcher, share deltas to their weights, "
                                     "basket performance")
    fw.add_argument("action", choices=["check", "login", "delta", "perf", "context"], nargs="?", default="check",
                    help="check = read the channels now; login = sign in to Discord yourself; delta = your shares "
                         "vs their weights; perf = basket performance; context = what the models are told about them")
    fw.add_argument("--dry-run", action="store_true", help="check: write the email to out/ instead of sending")
    fw.add_argument("--seed", action="store_true", help="check: record current messages without emailing")
    fw.add_argument("--basket", default="phase3", help="perf: which basket in data/lead/book.yaml")
    ab = sub.add_parser("agent-backtest", help="the Gemini agent on past alerts via the Batch API (test --db only)")
    ab.add_argument("--alert", type=int, nargs="+", required=True)
    ab.add_argument("--arms", nargs="+", default=["new", "old"],
                    help="labels: old = the prompt and brief before 2026-12-18; any other = as they are now")
    ab.add_argument("--budget", type=float, default=2.0, help="stop sending batches past this many dollars")
    ab.add_argument("--seed-regime", action="store_true", help="first write past monthly regime calls into the test db")
    tr = sub.add_parser("traces", help="send agent runs to Arize Phoenix (http://localhost:6006) to view as traces")
    tr.add_argument("--plan", type=int, metavar="N", help="send one plan's run")
    tr.add_argument("--backfill", action="store_true", help="send every saved plan (once: each send is a new trace)")
    i = sub.add_parser("install-schedule", help="write (and optionally load) the launchd job")
    i.add_argument("--load", action="store_true")

    args = p.parse_args(argv)
    _setup_logging(args.verbose)
    settings = load_settings()
    from . import llmlog
    llmlog.configure(settings.raw)
    if args.db:
        db.DB_PATH = Path(args.db).resolve()
    llmlog.set_run(" ".join(["retire", *(argv if argv is not None else sys.argv[1:])])[len("retire "):],
                   db_name=Path(db.DB_PATH).name)
    globals()["cmd_" + args.cmd.replace("-", "_")](settings, args)
