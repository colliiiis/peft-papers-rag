"""Topical pre-filter for the candidate papers and the explicit corpus list.

audit : print a random sample of the kept papers so you can count the off-scope ones.
score : classify every candidate (A / A2 = keep, B = needs a human look, drop) and print the review list.
build : write data/corpus/corpus.csv from tiers A and A2 plus the B papers you chose to keep.

The thresholds are a first version: they are heuristics on title and abstract, not a measurement of
topical relevance. Every drop reason is recorded so the effect of the rules can be inspected.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

TERMS = {
    "parameter-efficient": r"parameter[- ]efficient",
    "peft": r"\bpeft\b",
    "lora": r"\blora\b",
    "qlora": r"\bqlora\b",
    "low-rank adaptation": r"low[- ]rank (?:adapt|update)",
    "adapter": r"\badapters?\b",
    "prefix-tuning": r"prefix[- ]tuning",
    "prompt-tuning": r"prompt[- ]tuning|p-tuning|(?:soft|continuous) prompts?",
    "dora": r"\bdora\b",
}
_TERMS = {name: re.compile(rx, re.IGNORECASE) for name, rx in TERMS.items()}

# Off-domain signals in the TITLE send a paper to manual review (they never drop it automatically).
_OFF_DOMAIN = re.compile(
    r"\b(object detection|images?|vision|visual|speech|asr|whisper|robot\w*|imitation learning|aerial|"
    r"remote sensing|video|segmentation|diffusion|audio|3d|time[- ]series|forecasting|neural fields?)\b",
    re.IGNORECASE,
)
# "LoRa" the radio technology, not LoRA the fine-tuning method.
_RADIO = re.compile(r"lorawan|lpwan|\biot\b|wireless|internet of things|long[- ]range|low[- ]power wide", re.IGNORECASE)

# Scope: language models. Distinct words per domain are counted in title + abstract.
_TEXT = re.compile(
    r"\b(language models?|llms?|nlp|natural language|text|bert|gpt\w*|llama\w*|roberta|t5|instruction tuning|"
    r"question answering|summari[sz]ation|translation|code generation)\b",
    re.IGNORECASE,
)
_NON_TEXT = re.compile(
    r"\b(images?|vision|visual|vit|speech|audio|asr|whisper|diffusion|robot\w*|video|segmentation|"
    r"object detection|point clouds?|remote sensing|imaging|3d|time[- ]series|forecasting|neural fields?)\b",
    re.IGNORECASE,
)
# "hate speech" is text; "text-to-image" is not a language-model signal (but "image" still counts as non-text).
_FALSE_FRIENDS = re.compile(r"hate speech|free speech", re.IGNORECASE)
_NOT_TEXT_SIGNAL = re.compile(r"text[- ]to[- ](?:image|video|speech)", re.IGNORECASE)

MIN_YEAR = 2019
MIN_ABSTRACT_AUTO = 3   # distinct PEFT terms in the abstract needed to keep a paper whose title has none


def arxiv_year(arxiv_id: str) -> int | None:
    """Submission year from the identifier (the OAI 'created' field is not reliable for this)."""
    m = re.match(r"^(\d{2})\d{2}\.\d{4,5}$", arxiv_id)
    if m:
        return 2000 + int(m.group(1))
    m = re.match(r"^[a-z.-]+/(\d{2})\d{2}\d{3}$", arxiv_id)
    if m:
        yy = int(m.group(1))
        return 1900 + yy if yy >= 91 else 2000 + yy
    return None


def domain_terms(title: str, abstract: str) -> tuple[list[str], list[str]]:
    """Distinct text-domain and non-text-domain words found in title + abstract."""
    text = _FALSE_FRIENDS.sub(" ", f"{title} {abstract}")
    texts = sorted({m.group(0).lower() for m in _TEXT.finditer(_NOT_TEXT_SIGNAL.sub(" ", text))})
    non_texts = sorted({m.group(0).lower() for m in _NON_TEXT.finditer(text)})
    return texts, non_texts


def matched_terms(text: str) -> list[str]:
    return [name for name, rx in _TERMS.items() if rx.search(text)]


def classify(rec: dict, min_abstract_auto: int = MIN_ABSTRACT_AUTO) -> dict:
    title, abstract = rec.get("title", "") or "", rec.get("abstract", "") or ""
    year = arxiv_year(rec["id"])
    t_terms, a_terms = matched_terms(title), matched_terms(abstract)
    flags = sorted({m.group(0).lower() for m in _OFF_DOMAIN.finditer(_FALSE_FRIENDS.sub(" ", title))})
    text_terms, nontext_terms = domain_terms(title, abstract)
    terms = set(t_terms) | set(a_terms)

    if year is not None and year < MIN_YEAR:
        tier, reason = "drop", "before_2019"
    elif _RADIO.search(f"{title} {abstract}") and not (terms - {"lora"}):
        tier, reason = "drop", "lora_radio"
    elif not terms:
        tier, reason = "drop", "no_peft_terms"
    elif not t_terms and len(a_terms) == 1:
        tier, reason = "drop", "weak_signal"
    elif len(nontext_terms) >= 2 and not text_terms:
        tier, reason = "drop", "non_text_domain"
    elif len(nontext_terms) >= 2 and len(nontext_terms) > len(text_terms):
        tier, reason = "B", "mixed_domain"
    elif t_terms and not flags:
        tier, reason = "A", "title_term"
    elif not t_terms and len(a_terms) >= min_abstract_auto and not flags:
        tier, reason = "A2", "abstract_terms"
    else:
        tier, reason = "B", "off_domain_title" if flags else "few_abstract_terms"
    return {
        "id": rec["id"], "title": title, "abstract": abstract, "year": year,
        "license_class": rec.get("license_class"), "tier": tier, "reason": reason,
        "title_terms": t_terms, "abstract_terms": a_terms, "flags": flags,
        "text_terms": text_terms, "nontext_terms": nontext_terms,
    }


def _read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _dedupe(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return out


def review_order(scored: list[dict]) -> list[dict]:
    """Tier B papers, most PEFT-like first (stable, so the numbering does not move between runs)."""
    b = [s for s in scored if s["tier"] == "B"]
    return sorted(b, key=lambda s: (-(len(s["title_terms"]) + len(s["abstract_terms"])), s["id"]))


def cmd_score(args) -> None:
    scored = [classify(r) for r in _dedupe(_read_jsonl(args.candidates))]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for s in scored:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"{len(scored)} candidates -> tiers:", dict(Counter(s["tier"] for s in scored)))
    print("drop reasons:", dict(Counter(s["reason"] for s in scored if s["tier"] == "drop")))
    kept = [s for s in scored if s["tier"] in {"A", "A2"}]
    print("kept automatically (A+A2) by year:", dict(sorted(Counter(s["year"] for s in kept).items())))
    print("kept automatically by licence class:", dict(Counter(s["license_class"] for s in kept)))

    order = review_order(scored)
    print(f"\n=== review list: showing {min(args.show, len(order))} of {len(order)} tier-B papers ===")
    for i, s in enumerate(order[: args.show], 1):
        print(f"[{i:>2}] {s['id']} | {s['year']} | {s['license_class']} | "
              f"terms={','.join(dict.fromkeys(s['title_terms'] + s['abstract_terms']))} | flags={','.join(s['flags'])} | "
              f"text={s['text_terms']} nontext={s['nontext_terms']}")
        print(f"     {s['title'][:120]}")
        print(f"     abstract: {' '.join(s['abstract'].split())[:240]}")


def cmd_audit(args) -> None:
    """Print a seeded random sample of automatically kept papers, to measure how many are off-scope."""
    kept = sorted((s for s in _read_jsonl(args.scored) if s["tier"] in {"A", "A2"}), key=lambda s: s["id"])
    sample = random.Random(args.seed).sample(kept, min(args.n, len(kept)))
    print(f"audit sample: {len(sample)} of {len(kept)} automatically kept papers (seed={args.seed})")
    for i, s in enumerate(sample, 1):
        print(f"[{i:>2}] {s['id']} | {s['tier']} | {s['title'][:120]}")
        print(f"     abstract: {' '.join(s['abstract'].split())[:200]}")


def cmd_build(args) -> None:
    scored = _read_jsonl(args.scored)
    order = review_order(scored)
    shown = order[: args.reviewed]
    keep = {x.strip() for x in args.keep.split(",") if x.strip()}
    exclude = {x.strip() for x in args.exclude.split(",") if x.strip()}
    unknown = (keep | exclude) - {s["id"] for s in scored}
    if unknown:
        raise SystemExit(f"unknown ids (not in {args.scored}): {sorted(unknown)}")
    already = sorted(i for i in keep if any(s["id"] == i and s["tier"] in {"A", "A2"} for s in scored))
    if already:
        print(f"note: already included automatically, nothing to do for: {already}")

    chosen = []
    for s in scored:
        if s["id"] in exclude:  # manual removal of an automatically kept paper
            continue
        if s["tier"] in {"A", "A2"}:
            chosen.append((s, "auto"))
        elif s["id"] in keep:  # tier B, or a manual override of an automatic drop
            chosen.append((s, "manual_keep"))
    chosen.sort(key=lambda x: x[0]["id"])
    if len(chosen) > args.max:
        rng = random.Random(args.seed)
        chosen = sorted(rng.sample(chosen, args.max), key=lambda x: x[0]["id"])
        print(f"WARNING: corpus capped at {args.max} by seeded random sampling (seed={args.seed})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "corpus.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "year", "license_class", "tier", "decision", "title"])
        for s, decision in chosen:
            w.writerow([s["id"], s["year"], s["license_class"], s["tier"], decision, s["title"]])
    decisions = {
        "reviewed_ids": [s["id"] for s in shown],
        "kept_after_review": sorted(keep),
        "excluded_manually": sorted(exclude),
        "rules": {"min_year": MIN_YEAR, "min_abstract_auto": MIN_ABSTRACT_AUTO, "terms": TERMS},
    }
    (out_dir / "review_decisions.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")

    print(f"corpus: {len(chosen)} papers -> {out_dir / 'corpus.csv'}")
    print("by decision:", dict(Counter(d for _, d in chosen)))
    print("by licence class:", dict(Counter(s['license_class'] for s, _ in chosen)))
    print("by year:", dict(sorted(Counter(s['year'] for s, _ in chosen).items())))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score", help="classify candidates and print the review list")
    sc.add_argument("--candidates", default="data/processed/candidates.jsonl")
    sc.add_argument("--out", default="data/processed/scored.jsonl")
    sc.add_argument("--show", type=int, default=80, help="how many tier-B papers to print")
    sc.set_defaults(func=cmd_score)
    au = sub.add_parser("audit", help="sample automatically kept papers to estimate the error rate")
    au.add_argument("--scored", default="data/processed/scored.jsonl")
    au.add_argument("--n", type=int, default=40)
    au.add_argument("--seed", type=int, default=7)
    au.set_defaults(func=cmd_audit)
    bd = sub.add_parser("build", help="write the explicit corpus list")
    bd.add_argument("--scored", default="data/processed/scored.jsonl")
    bd.add_argument("--out-dir", default="data/corpus")
    bd.add_argument("--keep", default="", help="comma-separated ids of tier-B papers to keep")
    bd.add_argument("--exclude", default="", help="comma-separated ids to remove even if kept automatically")
    bd.add_argument("--reviewed", type=int, default=80, help="how many tier-B papers were shown by score --show")
    bd.add_argument("--max", type=int, default=300)
    bd.add_argument("--seed", type=int, default=42)
    bd.set_defaults(func=cmd_build)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
