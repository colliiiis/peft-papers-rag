import csv
import json

import pytest

from peft_rag.evalset import load_ok_papers, main, outline, sample_papers


def _write(tmp_path, n_ok=10):
    corpus = tmp_path / "corpus.csv"
    sections = tmp_path / "sections.jsonl"
    with corpus.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "year", "license_class", "tier", "decision", "title"])
        for i in range(n_ok + 2):
            w.writerow([f"2401.{i:05d}", 2024, "cc-open", "A", "auto", f"Paper {i}"])
    lines = []
    for i in range(n_ok + 2):
        ok = i < n_ok
        secs = [
            {"kind": "section", "label": "1", "title": "Intro", "text": "x", "n_chars": 100},
            {"kind": "section", "label": "2", "title": "Parent", "text": "", "n_chars": 0},
            {"kind": "subsection", "label": "2.1", "title": "Child", "text": "y", "n_chars": 50},
        ] if ok else []
        lines.append(json.dumps({"id": f"2401.{i:05d}", "status": "ok" if ok else "no_html", "title": f"Paper {i}",
                                 "license_class": "cc-open", "sections": secs}))
    sections.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sections, corpus


def test_only_ok_papers_are_candidates(tmp_path):
    sections, corpus = _write(tmp_path)
    papers = load_ok_papers(sections, corpus)
    assert len(papers) == 10 and papers[0]["year"] == "2024"


def test_outline_skips_empty_parent_headings():
    secs = [{"label": "1", "title": "Intro", "n_chars": 5}, {"label": "2", "title": "Parent", "n_chars": 0},
            {"label": "2.1", "title": "Child", "n_chars": 7}]
    assert outline(secs) == "1 Intro (5) | 2.1 Child (7)"


def test_sampling_is_deterministic_and_split_by_paper(tmp_path):
    sections, corpus = _write(tmp_path)
    papers = load_ok_papers(sections, corpus)
    a = sample_papers(papers, 5, seed=1, dev_fraction=0.4)
    b = sample_papers(papers, 5, seed=1, dev_fraction=0.4)
    assert [p["id"] for p in a] == [p["id"] for p in b]
    assert [p["split"] for p in a] == [p["split"] for p in b]
    assert len({p["id"] for p in a}) == 5
    assert sum(p["split"] == "dev" for p in a) == 2


def test_cannot_sample_more_than_available(tmp_path):
    sections, corpus = _write(tmp_path)
    with pytest.raises(SystemExit):
        sample_papers(load_ok_papers(sections, corpus), 11, seed=1, dev_fraction=0.4)


def test_cli_writes_papers_csv(tmp_path):
    sections, corpus = _write(tmp_path)
    out = tmp_path / "eval" / "papers.csv"
    main(["sample", "--sections", str(sections), "--corpus", str(corpus), "--out", str(out), "--n", "6"])
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 6 and rows[0]["order"] == "1"
    assert rows[0]["arxiv_url"].startswith("https://arxiv.org/abs/2401.")
    assert "2.1 Child (50)" in rows[0]["outline"] and "Parent" not in rows[0]["outline"]
