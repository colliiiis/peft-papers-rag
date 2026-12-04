import csv
import json

from peft_rag.session import (
    count_csv_rows,
    count_lines,
    count_ok,
    find_backups,
    restore_sections,
    run_session,
)


def _write_corpus(repo, n):
    p = repo / "data" / "corpus"
    p.mkdir(parents=True)
    with (p / "corpus.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "year", "license_class", "tier", "decision", "title"])
        for i in range(n):
            w.writerow([f"2401.{i:05d}", 2024, "cc-open", "A", "auto", f"Paper {i}"])


def _sections_file(path, n, ok=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    secs = [{"kind": "section", "label": "1", "title": "Intro", "text": "x" * 20, "n_chars": 20}]
    path.write_text("\n".join(json.dumps({"id": f"2401.{i:05d}", "status": "ok" if ok else "no_html",
                                          "title": f"Paper {i}", "sections": secs}) for i in range(n)) + "\n",
                    encoding="utf-8")


def test_counters(tmp_path):
    f = tmp_path / "s.jsonl"
    assert count_lines(f) == -1 and count_csv_rows(f) == -1 and count_ok(f) == 0
    _sections_file(f, 3)
    assert count_lines(f) == 3 and count_ok(f) == 3


def test_restore_picks_the_backup_with_the_right_number_of_records(tmp_path):
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    _sections_file(drive / "peft-papers-rag-backup" / "processed" / "sections.jsonl", 27)
    _sections_file(drive / "peft-papers-rag-backup-0112" / "processed" / "sections.jsonl", 5)
    assert len(find_backups(drive)) == 2
    assert restore_sections(repo, drive, 5) == "peft-papers-rag-backup-0112"
    assert count_lines(repo / "data" / "processed" / "sections.jsonl") == 5
    assert restore_sections(repo, drive, 99) == ""


def test_session_restores_creates_papers_and_backs_up(tmp_path):
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    _write_corpus(repo, 5)
    _sections_file(repo / "data" / "processed" / "sections.jsonl", 2)      # partial file, as in the real incident
    _sections_file(drive / "peft-papers-rag-backup-0112" / "processed" / "sections.jsonl", 5)
    steps = run_session(repo, drive, run_tests=False, n_papers=3)
    results = {s: (st, d) for s, st, d in steps}
    assert any(s == "sections.jsonl" and "restored from Drive" in d for s, _, d in steps)
    assert results["sections.jsonl"][0] == "OK"
    assert count_lines(repo / "data" / "processed" / "sections.jsonl") == 5
    assert results["papers.csv"][0] == "NEW" and (repo / "data" / "eval" / "papers.csv").exists()
    assert results["questions"][0] == "SKIP"
    assert results["backup"][0] == "OK"
    assert (drive / "peft-papers-rag-backup-latest" / "processed" / "sections.jsonl").exists()
    # second run changes nothing
    again = {s: st for s, st, _ in run_session(repo, drive, run_tests=False, n_papers=3)}
    assert again["papers.csv"] == "OK"


def test_incomplete_sections_are_not_backed_up_and_ask_for_parse(tmp_path):
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    drive.mkdir()
    _write_corpus(repo, 5)
    _sections_file(repo / "data" / "processed" / "sections.jsonl", 2)
    results = {s: st for s, st, _ in run_session(repo, drive, run_tests=False)}
    assert results["sections.jsonl"] == "WARN" and results["papers.csv"] == "SKIP"
    assert not (drive / "peft-papers-rag-backup-latest" / "processed").exists()


def test_missing_corpus_is_a_failure(tmp_path):
    results = run_session(tmp_path, tmp_path / "drive", run_tests=False)
    assert results[0][1] == "FAIL"
