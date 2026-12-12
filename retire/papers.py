"""The research library: the papers behind the sizing methods and trend rules, readable by the Opus agent.

The index (retire/papers.yaml) lists each paper's citation, the finding the brief relies on, and a free, legal
full-text link where one exists. `retire papers fetch` downloads those PDFs into data/papers/pdf/ and extracts
the text into data/papers/<id>.txt. SSRN refuses scripted downloads: save those PDFs by hand as
data/papers/pdf/<id>.pdf (from the paper's SSRN page) and run `retire papers fetch` again to extract them.

`read_paper` is the agent's tool. With no section it returns the citation, finding and table of contents; with a
section (or a character offset) it returns up to MAX_CHARS of the text.
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

import yaml

from .config import DATA_DIR

log = logging.getLogger(__name__)

INDEX_PATH = Path(__file__).with_name("papers.yaml")
PAPER_DIR = DATA_DIR / "papers"
PDF_DIR = PAPER_DIR / "pdf"
MAX_CHARS = 12000          # per read_paper call; the model pages through longer sections with offset
UA = "retirement-monitor/1.0 (personal research library)"

# Section headings in extracted text: "1 Introduction", "2.3 Data", "IV. Results", or a bare known heading.
KNOWN = r"(abstract|introduction|data|methodology|methods|results|robustness|conclusions?|discussion|appendix|references)"
HEADING = re.compile(rf"^\s*(?:(?:\d+(?:\.\d+)*\.?|[IVX]+\.)\s+[A-Z][^\n]{{2,80}}|{KNOWN})\s*$", re.I | re.M)


@lru_cache(maxsize=1)
def index() -> dict[str, dict]:
    return yaml.safe_load(INDEX_PATH.read_text()) or {}


def text_path(pid: str) -> Path:
    return PAPER_DIR / f"{pid}.txt"


def sections(text: str) -> list[dict]:
    """[{title, start, end}] from heading-like lines; one 'full text' section when none are found."""
    marks = [(m.start(), m.group(0).strip()) for m in HEADING.finditer(text)
             if not m.group(0).strip().endswith((".", ",", ";"))]     # sentences, not headings
    if not marks:
        return [{"title": "full text", "start": 0, "end": len(text)}]
    if marks[0][0] > 0:
        marks.insert(0, (0, "front matter"))
    out = []
    for i, (start, title) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        if end - start > 200 or i + 1 == len(marks):      # skip headings that are really table rows
            out.append({"title": title[:80], "start": start, "end": end})
    return out


def read_paper(paper_id: str = "list", section: str | None = None, offset: int = 0) -> dict:
    """The agent's tool. paper_id 'list' = the library. Otherwise the outline, or a section's text."""
    idx = index()
    pid = (paper_id or "list").strip().lower()
    if pid == "list":
        return {"papers": [{"id": k, "cite": v["cite"], "finding": v["finding"],
                            "full_text": text_path(k).exists()} for k, v in idx.items()],
                "how_to_use": "call read_paper with an id for its outline, then with a section title to read it"}
    if pid not in idx:
        raise ValueError(f"unknown paper {paper_id!r}; call read_paper with 'list' for the ids")
    p = idx[pid]
    head = {"id": pid, "cite": p["cite"], "finding": p["finding"], "url": p["url"]}
    path = text_path(pid)
    if not path.exists():
        return head | {"full_text": False,
                       "note": "the full text is not in the local library; rely on the finding above"}
    text = path.read_text(encoding="utf-8", errors="replace")
    secs = sections(text)
    if section is None and not offset:
        return head | {"full_text": True, "chars": len(text),
                       "sections": [{"title": s["title"], "chars": s["end"] - s["start"]} for s in secs],
                       "start": text[:2000]}
    if section is not None:
        want = section.strip().lower()
        hit = next((s for s in secs if s["title"].lower() == want), None) or \
            next((s for s in secs if want in s["title"].lower()), None)
        if hit is None:
            raise ValueError(f"no section {section!r}; sections: {[s['title'] for s in secs]}")
        lo, hi = hit["start"], hit["end"]
    else:
        lo, hi = 0, len(text)
    start = lo + max(0, int(offset))
    chunk = text[start:min(hi, start + MAX_CHARS)]
    nxt = start + len(chunk)
    return head | {"section": section or "full text", "offset": start - lo, "text": chunk,
                   "next_offset": (nxt - lo) if nxt < hi else None}


# ---------------------------------------------------------------------------------------------------- fetch

def extract(pdf: Path) -> str:
    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)   # font-encoding warnings don't affect the text

    pages = [(pg.extract_text() or "") for pg in PdfReader(str(pdf)).pages]
    text = "\n".join(pages)
    text = re.sub(r"-\n(?=[a-z])", "", text)           # re-join hyphenated words
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def fetch(ids: list[str] | None = None, *, download: bool = True) -> list[dict]:
    """Download the listed PDFs (where the host allows scripts) and extract any PDF in data/papers/pdf/."""
    import httpx

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for pid, p in index().items():
        if ids and pid not in ids:
            continue
        pdf = PDF_DIR / f"{pid}.pdf"
        status = "no free copy listed"
        if not pdf.exists() and p.get("pdf") and download:
            try:
                r = httpx.get(p["pdf"], follow_redirects=True, timeout=60, headers={"User-Agent": UA})
                if r.status_code == 200 and r.content[:4] == b"%PDF":
                    pdf.write_bytes(r.content)
                else:
                    status = f"download refused ({r.status_code}); save it by hand as {pdf}"
            except httpx.HTTPError as exc:
                status = f"download failed ({type(exc).__name__}); save it by hand as {pdf}"
        if pdf.exists():
            try:
                text = extract(pdf)
                text_path(pid).write_text(text, encoding="utf-8")
                status = f"ok: {len(text):,} characters, {len(sections(text))} sections"
            except Exception as exc:  # noqa: BLE001
                status = f"text extraction failed: {type(exc).__name__}: {exc}"
        out.append({"id": pid, "status": status})
    index.cache_clear()
    return out
