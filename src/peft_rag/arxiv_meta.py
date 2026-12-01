"""Collect candidate papers from arXiv and their licences (metadata only, no PDFs).

Two arXiv interfaces are used:
* the search API (Atom feed) to find candidate paper ids by topic;
* OAI-PMH (``arXiv`` metadata format) to read the licence of each paper, because the search API
  does not return it.

Run:  python -m peft_rag.arxiv_meta --max 100
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ATOM_API = "https://export.arxiv.org/api/query"
OAI_URL = "https://oaipmh.arxiv.org/oai"
NS_ATOM = {"a": "http://www.w3.org/2005/Atom"}
NS_OAI = {"o": "http://www.openarchives.org/OAI/2.0/", "x": "http://arxiv.org/OAI/arXiv/"}
USER_AGENT = "peft-papers-rag/0.0.1 (open-source research portfolio project)"
MIN_DELAY = 3.1  # seconds between requests to arXiv (arXiv asks for about one request per 3 s)

DEFAULT_TERMS = [
    "LoRA",
    "QLoRA",
    "parameter-efficient fine-tuning",
    "adapter tuning",
    "prefix tuning",
    "prompt tuning",
]
DEFAULT_CATEGORIES = ["cs.CL", "cs.LG", "cs.AI"]


class OaiError(Exception):
    """OAI-PMH returned an error (e.g. idDoesNotExist) or an unexpected payload."""


def arxiv_id_from_url(url: str) -> str:
    """'http://arxiv.org/abs/2106.09685v2' -> '2106.09685'; old style 'cs/0112017v1' -> 'cs/0112017'."""
    tail = url.split("/abs/", 1)[-1].strip()
    return re.sub(r"v\d+$", "", tail)


def build_query(terms: list[str], categories: list[str]) -> str:
    term_q = " OR ".join(f'abs:"{t}"' for t in terms)
    cat_q = " OR ".join(f"cat:{c}" for c in categories)
    return f"({term_q}) AND ({cat_q})"


def parse_atom(xml_text: str) -> list[dict]:
    """Parse an arXiv API Atom response into [{'id', 'title', 'published'}]; error entries are skipped."""
    root = ET.fromstring(xml_text)
    out = []
    for entry in root.findall("a:entry", NS_ATOM):
        id_url = (entry.findtext("a:id", default="", namespaces=NS_ATOM) or "").strip()
        if "/abs/" not in id_url:  # the API reports errors as a special entry
            continue
        title = " ".join((entry.findtext("a:title", default="", namespaces=NS_ATOM) or "").split())
        published = (entry.findtext("a:published", default="", namespaces=NS_ATOM) or "").strip()
        out.append({"id": arxiv_id_from_url(id_url), "title": title, "published": published})
    return out


def parse_oai_record(xml_text: str) -> dict:
    """Parse an OAI-PMH GetRecord response in the ``arXiv`` format. Licence is None if absent."""
    root = ET.fromstring(xml_text)
    err = root.find("o:error", NS_OAI)
    if err is not None:
        raise OaiError(f"{err.get('code')}: {(err.text or '').strip()}")
    meta = root.find(".//x:arXiv", NS_OAI)
    if meta is None:
        raise OaiError("no arXiv metadata element in response")

    def text(tag: str) -> str:
        return " ".join((meta.findtext(f"x:{tag}", default="", namespaces=NS_OAI) or "").split())

    return {
        "id": text("id"),
        "title": text("title"),
        "categories": text("categories").split(),
        "license": text("license") or None,
        "abstract": text("abstract"),
        "created": text("created"),
    }


def license_class(lic: str | None) -> str:
    """Coarse class: cc-open (by, by-sa, CC0), cc-restricted (NC/ND), arxiv-default, other, unknown."""
    if not lic:
        return "unknown"
    if "arxiv.org/licenses" in lic:
        return "arxiv-default"
    m = re.search(r"creativecommons\.org/licenses/([a-z-]+)/", lic)
    if m:
        return "cc-open" if m.group(1) in {"by", "by-sa"} else "cc-restricted"
    if "publicdomain/zero" in lic:
        return "cc-open"
    return "other"


_last_request = 0.0


def http_get(url: str, retries: int = 5) -> str:
    global _last_request
    for attempt in range(retries):
        wait = MIN_DELAY - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            _last_request = time.monotonic()
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                try:
                    delay = int(e.headers.get("Retry-After", "10"))
                except ValueError:
                    delay = 10
                time.sleep(delay)
            else:
                raise
        except urllib.error.URLError:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}")


def search_candidates(max_total: int, terms=None, categories=None, page_size: int = 100) -> list[dict]:
    query = build_query(terms or DEFAULT_TERMS, categories or DEFAULT_CATEGORIES)
    found: dict[str, dict] = {}
    start = 0
    while len(found) < max_total:
        url = (
            f"{ATOM_API}?search_query={urllib.parse.quote(query)}"
            f"&start={start}&max_results={min(page_size, max_total - len(found))}"
            "&sortBy=relevance&sortOrder=descending"
        )
        page = parse_atom(http_get(url))
        if not page:
            break
        for item in page:
            found.setdefault(item["id"], item)
        start += len(page)
    return list(found.values())[:max_total]


def fetch_record(arxiv_id: str) -> dict:
    url = (
        f"{OAI_URL}?verb=GetRecord&identifier={urllib.parse.quote('oai:arXiv.org:' + arxiv_id)}"
        "&metadataPrefix=arXiv"
    )
    return parse_oai_record(http_get(url))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Collect candidate PEFT papers and their licences.")
    ap.add_argument("--out", default="data/processed/candidates.jsonl")
    ap.add_argument("--max", type=int, default=100, help="number of candidate papers")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():  # resume after an interrupted run
        done = {json.loads(line)["id"] for line in out.open(encoding="utf-8") if line.strip()}

    candidates = search_candidates(args.max)
    print(f"search returned {len(candidates)} candidates; {len(done)} already in {out}")
    with out.open("a", encoding="utf-8") as f:
        for i, cand in enumerate(candidates, 1):
            if cand["id"] in done:
                continue
            try:
                rec = fetch_record(cand["id"])
            except (OaiError, urllib.error.HTTPError, ET.ParseError) as e:
                rec = {"id": cand["id"], "title": cand["title"], "license": None, "error": str(e)}
            rec["license_class"] = license_class(rec.get("license"))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{i}/{len(candidates)}")

    rows = [json.loads(line) for line in out.open(encoding="utf-8") if line.strip()]
    print("\nlicence classes:", dict(Counter(r["license_class"] for r in rows)))
    print("raw licences:")
    for lic, n in Counter(r.get("license") for r in rows).most_common():
        print(f"  {n:4d}  {lic}")


if __name__ == "__main__":
    main()
 
