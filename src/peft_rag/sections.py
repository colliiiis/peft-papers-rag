"""Fetch arXiv's HTML rendering of a paper and split it into sections.

The markup is LaTeXML's: titles are <h1>..<h6 class="ltx_title ltx_title_<kind>">, numbers live in
<span class="ltx_tag">. Section ids are the visible numbers ("4.1", "A", "D.1") plus "abstract".
Paragraph-level headings are kept inline, the reference list is dropped, formulas become their
LaTeX ``alttext``. Downloaded pages are cached locally (data/raw/ is git-ignored).

Run:  python -m peft_rag.sections --limit 30
"""

from __future__ import annotations

import argparse
import csv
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
BODY_KINDS = {"section", "subsection", "subsubsection", "appendix"}


def _norm(text: str) -> str:
    return " ".join(text.replace("\xa0", " ").split())


def _clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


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
        self._used_labels: set[str] = set()
        self._tables: list[bool] = []
        self.heading_kinds: Counter = Counter()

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
        self.heading_kinds[kind] += 1
        title = full[len(tag_text):].strip() if tag_text and full.startswith(tag_text) else full
        label = re.sub(r"^Appendix\s+", "", tag_text).rstrip(".").strip() or None
        if kind == "document":
            self.title = full
        elif kind in SECTION_KINDS or kind == "bibliography":
            if kind == "abstract":
                label = "abstract"
            elif label is None and kind != "bibliography":
                self._unnumbered += 1
                label = _slug(title) or f"u{self._unnumbered}"
                if label in self._used_labels:
                    label = f"{label}-{self._unnumbered}"
            if label:
                self._used_labels.add(label)
            sec = {"kind": kind, "label": label, "title": title, "buf": [], "skip": kind == "bibliography"}
            self.sections.append(sec)
            self._cur = sec
        elif self._cur is not None and not self._cur["skip"]:
            end = "" if full[-1:] in ".:!?" else "."
            self._cur["buf"].append(f"\n{full}{end} ")  # paragraph-level heading stays inline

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
            attr = dict(attrs)
            alt = attr.get("alttext")
            if alt and not self._math:
                if self._heading is not None:
                    self._emit(alt)
                elif attr.get("display") == "block":
                    self._emit(f"$${alt}$$")
                else:
                    self._emit(f"${alt}$")
            self._math += 1
            return
        if self._math:
            return
        classes = _classes(attrs)
        if tag == "table":
            self._tables.append(any("eqn" in c or "equation" in c for c in classes))
            return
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
        if tag == "table" and self._tables:
            self._tables.pop()
            if self._cur is not None and not self._cur["skip"]:
                self._cur["buf"].append("\n")
            return
        if self._cur is None or self._cur["skip"]:
            return
        in_table = bool(self._tables)
        in_equation = in_table and self._tables[-1]
        if tag == "tr":
            self._cur["buf"].append("\n")
        elif tag in {"td", "th"}:
            self._cur["buf"].append(" " if in_equation else " | ")
        elif tag in {"p", "li", "figcaption"}:
            self._cur["buf"].append(" " if in_table else "\n")

    def handle_data(self, data):
        if self._skip or self._math:
            return
        # Newlines in the HTML source are just whitespace; real line breaks come from block tags.
        self._emit(re.sub(r"\s+", " ", data))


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
    return {"title": parser.title, "sections": sections, "heading_kinds": dict(parser.heading_kinds)}


def usability_issues(parsed: dict, min_sections: int = 3, min_chars: int = 5000) -> list[str]:
    """Reasons why a parsed page does not look like a real paper (empty list = usable).

    Text of subsections counts too: many papers keep most text below the top-level headings.
    The title is not required here, it can be taken from the arXiv metadata instead.
    """
    issues = []
    top = [s for s in parsed["sections"] if s["kind"] in {"section", "appendix"}]
    if len(top) < min_sections:
        issues.append(f"few_sections({len(top)})")
    total = sum(s["n_chars"] for s in parsed["sections"] if s["kind"] in BODY_KINDS)
    if total < min_chars:
        issues.append(f"short_text({total})")
    return issues


def is_usable(parsed: dict, min_sections: int = 3, min_chars: int = 5000) -> bool:
    """A real paper has several top-level sections and a reasonable amount of text."""
    return not usability_issues(parsed, min_sections, min_chars)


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


def load_rows(path: str | Path) -> list[dict]:
    """Rows with at least an 'id': a JSONL file of candidates or the corpus.csv written by corpus.py."""
    p = Path(path)
    if p.suffix == ".csv":
        with p.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _outline(parsed: dict, preview: int = 150, n_preview: int = 3) -> str:
    lines = []
    for s in parsed["sections"]:
        lines.append(f"  [{s['label']!s:>8}] {s['kind']:<10} {s['n_chars']:>6} chars  {s['title'][:70]}")
    for s in parsed["sections"][:n_preview]:
        lines.append(f"--- {s['label']}: {s['text'][:preview]!r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Download arXiv HTML and split papers into sections.")
    ap.add_argument("--candidates", default="data/processed/candidates.jsonl",
                    help="candidates.jsonl or data/corpus/corpus.csv")
    ap.add_argument("--out", default=None,
                    help="default: data/processed/sections.jsonl for a full run (--limit 0), "
                         "data/processed/sections_sample.jsonl for a partial one")
    ap.add_argument("--cache", default="data/raw/html")
    ap.add_argument("--limit", type=int, default=30, help="0 = all papers")
    ap.add_argument("--show", default=None, help="print the outline of this arXiv id")
    ap.add_argument("--section", default=None, help="with --show: print the full text of this section label")
    args = ap.parse_args(argv)

    rows = load_rows(args.candidates)
    if args.limit:
        rows = rows[: args.limit]

    statuses: Counter = Counter()
    problems: list[tuple[str, str]] = []
    parsed_by_id: dict[str, dict] = {}
    first_ok = None
    out = Path(args.out or ("data/processed/sections_sample.jsonl" if args.limit else "data/processed/sections.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fout:
        for row in rows:
            html = fetch_html(row["id"], Path(args.cache))
            if html is None:
                status, parsed = "no_html", {"title": "", "sections": [], "heading_kinds": {}}
            else:
                parsed = parse_sections(html)
                status = "ok" if is_usable(parsed) else "unusable"
            parsed_by_id[row["id"]] = parsed
            statuses[status] += 1
            if status != "ok":
                problems.append((row["id"], status))
            sizes = [s["n_chars"] for s in parsed["sections"]] or [0]
            empty = sum(1 for sec in parsed["sections"] if sec["n_chars"] == 0)
            print(f"{row['id']:<12} {status:<9} sections={len(parsed['sections']):>3} empty={empty:>2} "
                  f"chars={sum(sizes):>7} min={min(sizes):>6} max={max(sizes):>6}")
            if status == "unusable":
                print(f"{'':<12} issues={usability_issues(parsed)} headings={parsed['heading_kinds']}")
            if status == "ok" and first_ok is None:
                first_ok = row["id"]
            fout.write(json.dumps({"id": row["id"], "status": status, "license_class": row.get("license_class"),
                                   "title": parsed["title"] or row.get("title", ""), "sections": parsed["sections"]},
                                  ensure_ascii=False) + "\n")

    print("\nstatus counts:", dict(statuses))
    print("papers that are not ok:", problems)
    shown = args.show or first_ok
    if shown in parsed_by_id and parsed_by_id[shown]["sections"]:
        print(f"\noutline of {shown}: {parsed_by_id[shown]['title']}")
        print(_outline(parsed_by_id[shown]))
        if args.section:
            match = [s for s in parsed_by_id[shown]["sections"] if s["label"] == args.section]
            print(f"\n=== section {args.section} of {shown} ===")
            print(match[0]["text"] if match else "(no such section label)")


if __name__ == "__main__":
    main()
