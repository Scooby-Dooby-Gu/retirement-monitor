"""Read the lead trader's Discord channels with a headless Chrome and your own saved sign-in. Read-only.

Sign in once with `retire lead login` (a Chrome window opens; you type your own password). The session is
kept in data/discord-profile. Discord's terms do not allow automating a user account: this only reads,
a few times an hour, but Discord could still act on the account. Depends on Discord's page layout; if
that changes, reads fail and the monitor emails you.
"""
from __future__ import annotations

import logging
import os

from ..config import DATA_DIR

log = logging.getLogger(__name__)

PROFILE_DIR = DATA_DIR / "discord-profile"


def _guild() -> str:
    """The Discord server id, from LEAD_DISCORD_GUILD in .env (kept out of git)."""
    g = os.environ.get("LEAD_DISCORD_GUILD", "").strip()
    if not g:
        raise RuntimeError("Set LEAD_DISCORD_GUILD in .env to the Discord server id")
    return g

# The DOM read used by every check. Grouped messages carry no author; the caller fills it in.
_READ_JS = """() => [...document.querySelectorAll('li[id^="chat-messages-"]')].map(li => {
  // A reply carries a preview of the message it answers, with its own content/username ids: keep it apart, in
  // reply_to, so it is never mistaken for the post itself.
  const id = li.id.split('-').pop();
  const r = li.querySelector('[id^="message-reply-context-"]');
  const t = li.querySelector('[id^="message-timestamp-"] time') || li.querySelector('time');
  const a = [...li.querySelectorAll('[id^="message-username-"]')].find(e => !(r && r.contains(e)));
  const c = li.querySelector('#message-content-' + id);
  const imgs = [...li.querySelectorAll('a[href*="/attachments/"], img[src*="/attachments/"]')]
      .filter(e => !(r && r.contains(e)))
      .map(e => e.href || e.src).filter(u => /\\.(png|jpe?g|webp|gif)/i.test(u));
  let reply_to = null;
  if (r) {
    const rc = r.querySelector('[id^="message-content-"]');
    const ra = r.querySelector('[id^="message-username-"]') || r.querySelector('[class*="username"]');
    reply_to = {id: rc ? rc.id.split('-').pop() : null, author: ra ? ra.innerText.trim().replace(/^@/, '') : null,
                text: (rc || r).innerText.trim()};
  }
  return {id, time: t ? t.getAttribute('datetime') : null,
          author: a ? a.innerText.trim() : null, text: c ? c.innerText : '', imgs: [...new Set(imgs)], reply_to};
})"""


def _open(headless: bool):
    from playwright.sync_api import sync_playwright

    pw = sync_playwright().start()
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    kwargs = dict(user_data_dir=str(PROFILE_DIR), headless=headless, viewport={"width": 1280, "height": 900})
    try:  # real Chrome looks least like a bot; fall back to Playwright's Chromium
        ctx = pw.chromium.launch_persistent_context(channel="chrome", **kwargs)
    except Exception as exc:  # noqa: BLE001  (Chrome not installed, or a Playwright/Chrome version mismatch)
        log.info("Chrome didn't start (%s); using Playwright's Chromium", str(exc)[:200])
        ctx = pw.chromium.launch_persistent_context(**kwargs)
    return pw, ctx


def login(channel_id: str, wait_minutes: int = 10) -> bool:
    """Open a visible Chrome window on Discord and wait until you have signed in yourself."""
    pw, ctx = _open(headless=False)
    try:
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto(f"https://discord.com/channels/{_guild()}/{channel_id}")
        print("Sign in to Discord in the Chrome window that opened. This waits up to "
              f"{wait_minutes} minutes and closes by itself once the channel loads.")
        try:
            page.wait_for_selector('li[id^="chat-messages-"]', timeout=wait_minutes * 60_000)
        except Exception as exc:  # noqa: BLE001  (timed out, or the window was closed)
            log.warning("Discord sign-in not finished: %s", str(exc)[:200])
            return False
        page.wait_for_timeout(3000)  # let Discord save the session
        return True
    finally:
        ctx.close()
        pw.stop()


def read_channels(channels: dict[str, str], headless: bool = True) -> dict[str, list[dict]]:
    """Latest messages per channel {name: id} (oldest first), with image bytes. Raises if signed out."""
    pw, ctx = _open(headless=headless)
    out = {}
    try:
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        for name, cid in channels.items():
            # Discord can be slow right after the Mac wakes: wait longer, and reload once before giving up.
            for attempt in (1, 2):
                try:
                    page.goto(f"https://discord.com/channels/{_guild()}/{cid}", timeout=60_000)
                    page.wait_for_selector('li[id^="chat-messages-"]', timeout=60_000)
                    break
                except Exception as e:  # noqa: BLE001
                    if "/login" in page.url:
                        raise RuntimeError("Discord is signed out. Run: .venv/bin/python -m retire lead login") from e
                    if attempt == 2:
                        raise RuntimeError(f"#{name} did not load ({page.url})") from e
                    log.warning("#%s slow to load, retrying once", name)
            page.wait_for_timeout(2500)
            # Messages from blocked/ignored users (e.g. an old account) are hidden behind "Show".
            for b in page.get_by_role("button", name="Show").all()[:20]:
                try:
                    b.click(timeout=1000)
                except Exception as exc:  # noqa: BLE001  (the button moved or vanished: the post stays hidden)
                    log.debug("couldn't click Show on #%s: %s", name, str(exc)[:120])
            out[name] = page.evaluate(_READ_JS)
            # Image bytes, fetched with the signed-in session, so Opus can read posted lists.
            for m in out[name]:
                m["img_data"] = []
                for u in m["imgs"][:4]:
                    try:
                        r = ctx.request.get(u, timeout=20_000)
                        if r.ok:
                            m["img_data"].append((r.headers.get("content-type", "image/png").split(";")[0], r.body()))
                    except Exception:  # noqa: BLE001
                        log.warning("could not fetch image %s", u[:80])
    finally:
        ctx.close()
        pw.stop()
    return out
