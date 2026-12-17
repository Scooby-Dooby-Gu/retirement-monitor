"""Everything about following one trader's posts in a Discord server ("the lead trader").

  book.py     the trader's weights (data/lead/book.yaml) and the share delta for each account
  discord.py  the headless Chrome that reads the channels with your saved sign-in
  watch.py    the watcher job: new posts -> trade rule / classifier -> email with share deltas
  parse.py    the trade rule and the weights stated in a post's text (pure Python, no models)
  readers.py  the models that read posts: Opus (extract), the local Gemma, and Jev (classify)
  context.py  the trader's process and views from call notes, with the latest trades first (recency)
  perf.py     a basket's performance since entry

Who is followed, which server and channels, the posts and the book all live in git-ignored places:
data/lead/ (watch.yaml, book.yaml, trade_log.csv, context.md, calls/, history/) and .env
(LEAD_DISCORD_GUILD, LEAD_DISCORD_CHANNELS).
"""
from ..config import DATA_DIR, Settings, env

LEAD_DIR = DATA_DIR / "lead"
WATCH_YAML = LEAD_DIR / "watch.yaml"


def watch_yaml() -> dict:
    """data/lead/watch.yaml as a dict ({} if missing)."""
    if not WATCH_YAML.exists():
        return {}
    import yaml

    return yaml.safe_load(WATCH_YAML.read_text()) or {}


def env_channels() -> dict[str, str]:
    """Channels to read {name: id}, from LEAD_DISCORD_CHANNELS in .env ("name=id,name=id"; kept out of git)."""
    pairs = (p.split("=", 1) for p in env("LEAD_DISCORD_CHANNELS").split(",") if "=" in p)
    return {k.strip(): v.strip() for k, v in pairs if v.strip()}


def cfg(settings: Settings) -> dict:
    c = {"enabled": False, "display_name": "Lead trader", "authors": [], "channels": env_channels(),
         "list_channels": [],          # channels whose posts are portfolio lists: every post there counts as a trade
         "every_minutes": 15,
         "hours": ["06:00", "22:00"], "extract_with_opus": True, "headless": True,
         "email_chatter": False, "history_days": 180,
         "digest": True, "digest_at": "21:45",   # one evening email (ET) listing the day's held-back posts
         # Routing (classifier "jev", the default): Python's trade rule (looks_like_trade) catches trades and they
         # are always emailed; the local Gemma reads them for tickers and weights (extract_with "gemma"), and
         # Python turns weights into shares. Every other batch goes to TypeSafe Jev on OpenRouter's Decisions API,
         # which labels it trade / view_change / chatter; chatter is logged, not emailed.
         # classifier "opus" is the older single Opus call that reads and sorts everything.
         "classifier": "jev", "extract_with": "gemma", "jev_model": "typesafe/jev-1.14", "jev_history_days": 180,
         "chatter_threshold": 0.5}     # suppress only when Jev gives chatter at least this probability
    c.update(watch_yaml())                              # data/lead/watch.yaml (git-ignored)
    c.update(settings.raw.get("leadwatch") or {})        # a config.yaml section, if any, wins
    return c
