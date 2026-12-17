"""Everything about following one trader's posts in a Discord server ("the lead trader").

  book.py     the trader's weights (data/lead/book.yaml) and the share delta for each account
  discord.py  the headless Chrome that reads the channels with your saved sign-in
  watch.py    the watcher job: new posts -> trade rule / classifier -> email with share deltas
  context.py  the trader's process and views from call notes, with the latest trades first (recency)
  perf.py     a basket's performance since entry

Who is followed, which server and channels, the posts and the book all live in git-ignored places:
data/lead/ (watch.yaml, book.yaml, trade_log.csv, context.md, calls/, history/) and .env
(LEAD_DISCORD_GUILD, LEAD_DISCORD_CHANNELS).
"""
from ..config import DATA_DIR

LEAD_DIR = DATA_DIR / "lead"
WATCH_YAML = LEAD_DIR / "watch.yaml"


def watch_yaml() -> dict:
    """data/lead/watch.yaml as a dict ({} if missing)."""
    if not WATCH_YAML.exists():
        return {}
    import yaml

    return yaml.safe_load(WATCH_YAML.read_text()) or {}
