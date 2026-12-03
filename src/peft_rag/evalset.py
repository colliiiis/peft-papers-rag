"""Helpers for building the evaluation question set.

sample : choose the papers questions will be written about and freeze the dev/test split by paper.
check  : validate data/eval/questions.csv against the parsed papers and (optionally) write questions.jsonl.

The split is decided here, before any retrieval experiment, and written to data/eval/papers.csv
(tracked in git). Questions inherit the split of their gold paper, so test papers never leak into dev.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from peft_rag.schema import QAItem, validate_items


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


REQUIRED = ["base_id", "lang", "type", "source", "paper", "section", "question", "answer", "evidence", "notes"]
TYPES = {"factoid", "numeric", "multi_hop", "unanswerable"}
SOURCES = {"human", "llm_edited"}
TARGETS = {"factoid": 28, "numeric": 16, "multi_hop": 14, "unanswerable": 12}
PAIR_FIELDS = ["type", "source", "paper", "section", "answer", "evidence"]
_CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)


def norm(text: str) -> str:
    """Lower-case, punctuation-free text for tolerant substring matching."""
    return " ".join(re.sub(r"[^0-9a-zа-яё]+", " ", text.lower()).split())


def hash_split(base_id: str, dev_fraction: float) -> str:
    """Split for questions without a gold paper (unanswerable), fixed by the id alone."""
    bucket = int(hashlib.sha1(base_id.encode("utf-8")).hexdigest(), 16) % 1000
    return "dev" if bucket < dev_fraction * 1000 else "test"


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{4,}", norm(text)))


def load_papers_csv(path: str | Path) -> dict[str, dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def load_sections(path: str | Path) -> dict[str, dict[str, dict]]:
    """{paper id: {section label: section dict}} for papers with status ok."""
    out: dict[str, dict[str, dict]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec["status"] == "ok":
                    out[rec["id"]] = {s["label"]: s for s in rec["sections"]}
    return out


def check_questions(rows: list[dict], papers: dict[str, dict], sections: dict[str, dict[str, dict]],
                    dev_fraction: float = 0.4) -> tuple[list[dict], list[str], list[str], dict]:
    """Return (items, errors, warnings, stats). Items are built only for rows without errors."""
    errors: list[str] = []
    warnings: list[str] = []
    seen: dict[tuple[str, str], dict] = {}
    items: list[dict] = []
    overlaps: dict[str, list[float]] = {"human": [], "llm_edited": []}

    for line_no, raw in enumerate(rows, 2):
        r = {k: (v or "").strip() for k, v in raw.items()}
        loc = f"row {line_no} ({r.get('base_id', '?')}-{r.get('lang', '?')})"
        n_err = len(errors)
        if not re.fullmatch(r"b\d{3}", r["base_id"]):
            errors.append(f"{loc}: base_id must look like b001")
        if r["lang"] not in {"en", "ru"}:
            errors.append(f"{loc}: lang must be en or ru")
        if r["type"] not in TYPES:
            errors.append(f"{loc}: type must be one of {sorted(TYPES)}")
        if r["source"] not in SOURCES:
            errors.append(f"{loc}: source must be human or llm_edited")
        if not r["question"]:
            errors.append(f"{loc}: empty question")
        elif r["lang"] == "ru" and not _CYRILLIC.search(r["question"]):
            errors.append(f"{loc}: Russian question has no Cyrillic letters (not translated?)")
        elif r["lang"] == "en" and _CYRILLIC.search(r["question"]):
            errors.append(f"{loc}: English question contains Cyrillic letters")
        key = (r["base_id"], r["lang"])
        if key in seen:
            errors.append(f"{loc}: duplicate of an earlier row")
        seen[key] = r

        gold_docs: list[str] = []
        gold_sections: list[str] = []
        split = ""
        if r["type"] == "unanswerable":
            if any(r[k] for k in ("paper", "section", "answer", "evidence")):
                errors.append(f"{loc}: unanswerable questions must leave paper, section, answer and evidence empty")
            split = hash_split(r["base_id"], dev_fraction)
        elif r["type"] in TYPES:
            for k in ("paper", "section", "answer", "evidence"):
                if not r[k]:
                    errors.append(f"{loc}: {k} is required for answerable questions")
            gold_docs = [p.strip() for p in r["paper"].split(";") if p.strip()]
            for pid in gold_docs:
                if pid not in papers:
                    errors.append(f"{loc}: paper {pid} is not in papers.csv (not sampled)")
                elif pid not in sections:
                    errors.append(f"{loc}: paper {pid} has no parsed text")
            splits = {papers[p]["split"] for p in gold_docs if p in papers}
            if len(splits) > 1:
                errors.append(f"{loc}: gold papers are in different splits {sorted(splits)}")
            elif splits:
                split = splits.pop()
            texts: list[str] = []
            for tok in [t.strip() for t in r["section"].split(";") if t.strip()]:
                if ":" in tok:
                    pid, label = (x.strip() for x in tok.split(":", 1))
                elif len(gold_docs) == 1:
                    pid, label = gold_docs[0], tok
                else:
                    errors.append(f"{loc}: several papers, write sections as id:label ({tok})")
                    continue
                if pid not in gold_docs:
                    errors.append(f"{loc}: section {pid}:{label} belongs to a paper that is not listed in paper")
                    continue
                secs = sections.get(pid)
                if secs is None:
                    continue
                if label not in secs:
                    errors.append(f"{loc}: no section {label!r} in {pid} (available: {', '.join(list(secs)[:12])} ...)")
                elif secs[label]["n_chars"] == 0:
                    errors.append(f"{loc}: section {label} of {pid} is an empty parent heading, use a subsection")
                else:
                    texts.append(secs[label]["text"])
                    gold_sections.append(f"{pid}:{label}")
            if r["evidence"]:
                if len(r["evidence"].split()) > 15:
                    errors.append(f"{loc}: evidence is longer than 15 words")
                elif texts and norm(r["evidence"]) not in norm(" ".join(texts)):
                    where = [f"{pid}:{lab}" for pid in gold_docs for lab, s in sections.get(pid, {}).items()
                             if norm(r["evidence"]) in norm(s["text"])]
                    hint = f"; found in {', '.join(where[:4])}" if where else "; not found anywhere in the parsed paper"
                    errors.append(f"{loc}: evidence not found in the gold section{hint}")
                elif texts and r["lang"] == "en" and r["source"] in overlaps:
                    q, s_tok = _tokens(r["question"]), _tokens(" ".join(texts))
                    if q:
                        ov = len(q & s_tok) / len(q)
                        overlaps[r["source"]].append(ov)
                        if ov > 0.85:
                            warnings.append(f"{loc}: {ov:.0%} of the question's words occur in the gold section, "
                                            "check that it is paraphrased")
        if len(errors) == n_err and r["type"] in TYPES:
            items.append({"id": f"{r['base_id']}-{r['lang']}", "base_id": r["base_id"], "lang": r["lang"],
                          "question": r["question"], "type": r["type"], "split": split,
                          "gold_docs": gold_docs, "gold_sections": gold_sections,
                          "answer": r["answer"] or None, "evidence": r["evidence"] or None, "source": r["source"]})

    by_base: dict[str, dict[str, dict]] = {}
    for (base, lang), r in seen.items():
        by_base.setdefault(base, {})[lang] = r
    for base, langs in sorted(by_base.items()):
        if set(langs) != {"en", "ru"}:
            errors.append(f"{base}: missing the {'ru' if 'en' in langs else 'en'} version")
            continue
        for k in PAIR_FIELDS:
            if langs["en"][k] != langs["ru"][k]:
                errors.append(f"{base}: field {k!r} differs between the EN and RU rows")

    base_types = Counter(next(iter(langs.values()))["type"] for langs in by_base.values())
    stats = {
        "base_questions": len(by_base),
        "items": len(seen),
        "by_type": {t: f"{base_types.get(t, 0)}/{n}" for t, n in TARGETS.items()},
        "by_source": dict(Counter(next(iter(langs.values()))["source"] for langs in by_base.values())),
        "by_split": dict(Counter(i["split"] for i in items if i["lang"] == "en")),
        "mean_question_overlap": {k: round(sum(v) / len(v), 2) for k, v in overlaps.items() if v},
    }
    return items, errors, warnings, stats


def cmd_check(args) -> None:
    with open(args.questions, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"questions file lacks columns: {missing}")
        rows = list(reader)
    items, errors, warnings, stats = check_questions(
        rows, load_papers_csv(args.papers), load_sections(args.sections), args.dev_fraction)
    print(f"{stats['base_questions']} base questions, {stats['items']} items (progress / target by type: {stats['by_type']})")
    print("source:", stats["by_source"], "| split of valid EN items:", stats["by_split"])
    print("mean share of question words found in the gold section (lower = more paraphrased):",
          stats["mean_question_overlap"] or "n/a")
    for w in warnings[:30]:
        print("WARNING", w)
    for e in errors[:60]:
        print("ERROR", e)
    if len(errors) > 60:
        print(f"... and {len(errors) - 60} more errors")
    print(f"\n{len(errors)} errors, {len(warnings)} warnings")
    if args.write:
        if errors:
            raise SystemExit("not writing questions.jsonl while there are errors")
        problems = validate_items([QAItem(**i) for i in items])
        if problems:
            raise SystemExit("schema problems: " + "; ".join(problems[:5]))
        out = Path(args.write)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for i in items:
                f.write(json.dumps(i, ensure_ascii=False) + "\n")
        print(f"wrote {len(items)} items to {out}")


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
    ck = sub.add_parser("check", help="validate questions.csv")
    ck.add_argument("--questions", default="data/eval/questions.csv")
    ck.add_argument("--papers", default="data/eval/papers.csv")
    ck.add_argument("--sections", default="data/processed/sections.jsonl")
    ck.add_argument("--dev-fraction", type=float, default=0.4)
    ck.add_argument("--write", default=None, help="write the validated items to this JSONL file")
    ck.set_defaults(func=cmd_check)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
