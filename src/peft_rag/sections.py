"""Fetch arXiv's HTML rendering of a paper and split it into sections.

The markup is LaTeXML's: titles are <h1>..<h6 class="ltx_title ltx_title_<kind>">, numbers live in
<span class="ltx_tag">. Section ids are the visible numbers ("4.1", "A", "D.1") plus "abstract".
Paragraph-level headings are kept inline, the reference list is dropped, formulas become their
LaTeX ``alttext``. Downloaded pages are cached locally (data/raw/ is git-ignored).

Run:  python -m peft_rag.sections --limit 30
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

from peft_rag.arxiv_meta import http_get

HTML_URL = "https://arxiv.org/html/{arxiv_id}"
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
SKIP_TAGS = {"script", "style", "nav", "svg", "noscript", "footer", "header", "button"}
SECTION_KINDS = {"abstract", "section", "subsection", "subsubsection", "appendix"}
NEWLINE_AFTER = {"p", "li", "tr", "figcaption"}


def _norm(text: str) -> str:
    return " ".join(text.replace("\xa0", " ").split())


def _clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def _classes(attrs) -> set[str]:
    return set((dict(attrs).get("class") or "").split())


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.sections: list[dict] = []
        self._cur: dict | None = None
        self._skip = 0
        self._math = 0
        self._heading: dict | None = None
        self._tag_depth = 0
        self._unnumbered = 0

    # --- helpers -------------------------------------------------------
    def _emit(self, text: str) -> None:
        if self._heading is not None:
            self._heading["buf"].append(text)
            if self._tag_depth:
                self._heading["tagbuf"].append(text)
        elif self._cur is not None and not self._cur["skip"]:
            self._cur["buf"].append(text)

    def _finish_heading(self) -> None:
        h = self._heading
        self._heading = None
        self._tag_depth = 0
        full = _norm("".join(h["buf"]))
        tag_text = _norm("".join(h["tagbuf"]))
        kind = h["kind"]
        title = full[len(tag_text):].strip() if tag_text and full.startswith(tag_text) else full
        label = re.sub(r"^Appendix\s+", "", tag_text).rstrip(".").strip() or None
        if kind == "document":
            self.title = full
        elif kind in SECTION_KINDS or kind == "bibliography":
            if kind == "abstract":
                label = "abstract"
            elif label is None and kind != "bibliography":
                self._unnumbered += 1
                label = f"u{self._unnumbered}"
            sec = {"kind": kind, "label": label, "title": title, "buf": [], "skip": kind == "bibliography"}
            self.sections.append(sec)
            self._cur = sec
        elif self._cur is not None and not self._cur["skip"]:
            self._cur["buf"].append(f"\n{full}. ")  # paragraph-level heading stays inline

    # --- HTMLParser hooks ---------------------------------------------
    def handle_starttag(self, tag, attrs):
        if self._skip:
            if tag in SKIP_TAGS:
                self._skip += 1
            return
        if tag in SKIP_TAGS:
            self._skip = 1
            return
        if tag == "math":
            alt = dict(attrs).get("alttext")
            if alt and not self._math:
                self._emit(alt)
            self._math += 1
            return
        if self._math:
            return
        classes = _classes(attrs)
        if tag in HEADING_TAGS and "ltx_title" in classes:
            kind = next((c[len("ltx_title_"):] for c in classes if c.startswith("ltx_title_")), "other")
            self._heading = {"tag": tag, "kind": kind, "buf": [], "tagbuf": []}
            self._tag_depth = 0
        elif self._heading is not None and tag == "span":
            if self._tag_depth:
                self._tag_depth += 1
            elif "ltx_tag" in classes:
                self._tag_depth = 1

    def handle_endtag(self, tag):
        if self._skip:
            if tag in SKIP_TAGS:
                self._skip -= 1
            return
        if tag == "math":
            self._math = max(0, self._math - 1)
            return
        if self._math:
            return
        if self._heading is not None:
            if tag == "span" and self._tag_depth:
                self._tag_depth -= 1
            elif tag == self._heading["tag"]:
                self._finish_heading()
            return
        if self._cur is None or self._cur["skip"]:
            return
        if tag in NEWLINE_AFTER:
            self._cur["buf"].append("\n")
        elif tag in {"td", "th"}:
            self._cur["buf"].append(" | ")

    def handle_data(self, data):
        if self._skip or self._math:
            return
        self._emit(data)


def parse_sections(html: str) -> dict:
    """Return {'title': str, 'sections': [{'kind','label','title','text','n_chars'}]}."""
    parser = _Parser()
    parser.feed(html)
    parser.close()
    sections = []
    for s in parser.sections:
        if s["skip"]:
            continue
        text = _clean("".join(s["buf"]))
        sections.append(
            {"kind": s["kind"], "label": s["label"], "title": s["title"], "text": text, "n_chars": len(text)}
        )
    return {"title": parser.title, "sections": sections}


def is_usable(parsed: dict, min_sections: int = 3, min_chars: int = 5000) -> bool:
    """A real paper has a title, several numbered sections and a reasonable amount of text."""
    body = [s for s in parsed["sections"] if s["kind"] in {"section", "appendix"}]
    return bool(parsed["title"]) and len(body) >= min_sections and sum(s["n_chars"] for s in body) >= min_chars


def fetch_html(arxiv_id: str, cache_dir: Path) -> str | None:
    """Download (or read from cache) the HTML page; None if arXiv has no HTML for this paper."""
    safe = arxiv_id.replace("/", "_")
    page = cache_dir / f"{safe}.html"
    missing = cache_dir / f"{safe}.404"
    if page.exists():
        return page.read_text(encoding="utf-8")
    if missing.exists():
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        html = http_get(HTML_URL.format(arxiv_id=arxiv_id))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            missing.touch()
            return None
        raise
    page.write_text(html, encoding="utf-8")
    return html


def _outline(parsed: dict, preview: int = 150, n_preview: int = 3) -> str:
    lines = []
    for s in parsed["sections"]:
        lines.append(f"  [{s['label']!s:>8}] {s['kind']:<10} {s['n_chars']:>6} chars  {s['title'][:70]}")
    for s in parsed["sections"][:n_preview]:
        lines.append(f"--- {s['label']}: {s['text'][:preview]!r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Download arXiv HTML and split papers into sections.")
    ap.add_argument("--candidates", default="data/processed/candidates.jsonl")
    ap.add_argument("--out", default="data/processed/sections.jsonl")
    ap.add_argument("--cache", default="data/raw/html")
    ap.add_argument("--limit", type=int, default=30)
    args = ap.parse_args(argv)

    with open(args.candidates, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()][: args.limit]

    statuses: Counter = Counter()
    first_ok = None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fout:
        for row in rows:
            html = fetch_html(row["id"], Path(args.cache))
            if html is None:
                status, parsed = "no_html", {"title": "", "sections": []}
            else:
                parsed = parse_sections(html)
                status = "ok" if is_usable(parsed) else "unusable"
            statuses[status] += 1
            sizes = [s["n_chars"] for s in parsed["sections"]] or [0]
            total = sum(sizes)
            print(f"{row['id']:<12} {status:<9} sections={len(parsed['sections']):>3} chars={total:>7} "
                  f"min={min(sizes):>6} max={max(sizes):>6}")
            if status == "ok" and first_ok is None:
                first_ok = (row["id"], parsed)
            fout.write(json.dumps({"id": row["id"], "status": status, "license_class": row.get("license_class"),
                                   "title": parsed["title"], "sections": parsed["sections"]},
                                  ensure_ascii=False) + "\n")

    print("\nstatus counts:", dict(statuses))
    if first_ok:
        print(f"\noutline of {first_ok[0]}: {first_ok[1]['title']}")
        print(_outline(first_ok[1]))


if __name__ == "__main__":
    main()
