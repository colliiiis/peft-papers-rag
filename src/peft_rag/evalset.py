"""Helpers for building the evaluation question set.

sample : choose the papers questions will be written about and freeze the dev/test split by paper.

The split is decided here, before any retrieval experiment, and written to data/eval/papers.csv
(tracked in git). Questions inherit the split of their gold paper, so test papers never leak into dev.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path


def load_ok_papers(sections_path: str | Path, corpus_path: str | Path) -> list[dict]:
    """Papers whose HTML was downloaded and parsed (status ok), joined with corpus.csv metadata."""
    with open(corpus_path, encoding="utf-8", newline="") as f:
        meta = {r["id"]: r for r in csv.DictReader(f)}
    papers = []
    with open(sections_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["status"] != "ok":
                continue
            m = meta.get(rec["id"], {})
            papers.append({
                "id": rec["id"],
                "title": rec.get("title") or m.get("title", ""),
                "year": m.get("year", ""),
                "license_class": m.get("license_class") or rec.get("license_class") or "",
                "sections": rec["sections"],
            })
    return sorted(papers, key=lambda p: p["id"])


def outline(sections: list[dict]) -> str:
    """Section ids as the reader sees them ('4.1', 'A', 'limitations'), empty parent headings left out."""
    return " | ".join(f"{s['label']} {s['title']} ({s['n_chars']})" for s in sections if s["n_chars"] > 0)


def sample_papers(papers: list[dict], n: int, seed: int, dev_fraction: float) -> list[dict]:
    """Seeded random sample in reading order; each paper gets a dev or test split."""
    if n > len(papers):
        raise SystemExit(f"asked for {n} papers but only {len(papers)} are available")
    rng = random.Random(seed)
    chosen = [dict(p) for p in rng.sample(papers, n)]
    dev_ids = set(rng.sample([p["id"] for p in chosen], round(n * dev_fraction)))
    for order, p in enumerate(chosen, 1):
        p["order"] = order
        p["split"] = "dev" if p["id"] in dev_ids else "test"
    return chosen


def cmd_sample(args) -> None:
    papers = load_ok_papers(args.sections, args.corpus)
    chosen = sample_papers(papers, args.n, args.seed, args.dev_fraction)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order", "id", "split", "year", "license_class", "title", "arxiv_url", "html_url", "outline"])
        for p in chosen:
            w.writerow([p["order"], p["id"], p["split"], p["year"], p["license_class"], p["title"],
                        f"https://arxiv.org/abs/{p['id']}", f"https://arxiv.org/html/{p['id']}", outline(p["sections"])])
    print(f"{len(chosen)} papers sampled from {len(papers)} usable ones (seed={args.seed}) -> {out}")
    print("split:", dict(Counter(p["split"] for p in chosen)))
    print("by year:", dict(sorted(Counter(p["year"] for p in chosen).items())))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("sample", help="sample papers and freeze the dev/test split")
    sp.add_argument("--sections", default="data/processed/sections.jsonl")
    sp.add_argument("--corpus", default="data/corpus/corpus.csv")
    sp.add_argument("--out", default="data/eval/papers.csv")
    sp.add_argument("--n", type=int, default=60)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--dev-fraction", type=float, default=0.4)
    sp.set_defaults(func=cmd_sample)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
