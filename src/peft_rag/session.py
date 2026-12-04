"""One command for a Colab session: check the data, restore what is missing, print a status report.

Run from the repository root (the single Colab cell in docs/COLAB.md does this):

    python -m peft_rag.session            # check, restore from Drive, create papers.csv, validate questions, back up
    python -m peft_rag.session --parse    # additionally download/parse the papers if sections.jsonl is incomplete

The command is idempotent: running it twice changes nothing the second time.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from peft_rag import evalset, sections

DRIVE_ROOT = Path("/content/drive/MyDrive")
BACKUP_NAME = "peft-papers-rag-backup-latest"


def count_lines(path: Path) -> int:
    if not path.exists():
        return -1
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def count_csv_rows(path: Path) -> int:
    if not path.exists():
        return -1
    with path.open(encoding="utf-8", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def count_ok(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip() and json.loads(line).get("status") == "ok")


def find_backups(drive_root: Path) -> list[Path]:
    if not drive_root.exists():
        return []
    found = [p for p in drive_root.glob("peft-papers-rag-backup*") if p.is_dir()]
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def restore_sections(repo: Path, drive_root: Path, expected: int) -> str:
    """Copy a complete sections.jsonl from the newest Drive backup that has exactly `expected` records."""
    target = repo / "data" / "processed" / "sections.jsonl"
    for backup in find_backups(drive_root):
        candidate = backup / "processed" / "sections.jsonl"
        if count_lines(candidate) == expected:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(candidate, target)
            return backup.name
    return ""


def back_up(repo: Path, drive_root: Path, sections_complete: bool) -> str:
    dest = drive_root / BACKUP_NAME
    done = []
    for name in ("corpus", "eval", "processed", "raw"):
        src = repo / "data" / name
        if not src.exists():
            continue
        if name == "processed" and not sections_complete:
            continue  # never overwrite a good backup with a partial file
        (dest / name).mkdir(parents=True, exist_ok=True)
        if shutil.which("rsync"):
            subprocess.run(["rsync", "-a", f"{src}/", f"{dest / name}/"], check=True)
        else:
            shutil.copytree(src, dest / name, dirs_exist_ok=True)
        done.append(name)
    return f"{dest.name}: {', '.join(done) or 'nothing to copy'}"


def _quiet(fn, *args) -> str:
    """Run a command-line entry point and return what it printed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            fn(*args)
        except SystemExit as e:
            if e.code not in (None, 0):
                buf.write(f"\n{e.code}\n")
    return buf.getvalue()


def run_session(repo: Path = Path("."), drive_root: Path = DRIVE_ROOT, parse: bool = False,
                do_backup: bool = True, run_tests: bool = True, n_papers: int = 60) -> list[tuple[str, str, str]]:
    repo = repo.resolve()
    results: list[tuple[str, str, str]] = []

    def add(step: str, status: str, detail: str) -> None:
        results.append((step, status, detail))
        print(f"[{status:<4}] {step}: {detail}")

    if run_tests:
        p = subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False, cwd=repo, capture_output=True, text=True)
        lines = (p.stdout or p.stderr).strip().splitlines()
        add("tests", "OK" if p.returncode == 0 else "FAIL", lines[-1] if lines else "no output")

    corpus = repo / "data" / "corpus" / "corpus.csv"
    expected = count_csv_rows(corpus)
    if expected < 0:
        add("corpus", "FAIL", "data/corpus/corpus.csv is missing: commit it to GitHub and run the cell again")
        return results
    add("corpus", "OK", f"{expected} papers in data/corpus/corpus.csv")

    sec = repo / "data" / "processed" / "sections.jsonl"
    have = count_lines(sec)
    if have != expected and drive_root.exists():
        source = restore_sections(repo, drive_root, expected)
        if source:
            add("sections.jsonl", "OK", f"restored from Drive ({source})")
            have = count_lines(sec)
    if have != expected and parse:
        tail = _quiet(sections.main, ["--candidates", str(corpus), "--cache", str(repo / "data/raw/html"),
                                      "--out", str(sec), "--limit", "0"]).strip().splitlines()[-30:]
        print("\n".join(line for line in tail if line.startswith(("status counts", "papers that are not ok"))))
        have = count_lines(sec)
    complete = have == expected
    if complete:
        add("sections.jsonl", "OK", f"{have} records, {count_ok(sec)} with usable text")
    elif have < 0:
        add("sections.jsonl", "WARN", "missing: run with --parse (about 25 minutes if the page cache is empty)")
    else:
        add("sections.jsonl", "WARN", f"incomplete ({have} of {expected}): run with --parse")

    papers = repo / "data" / "eval" / "papers.csv"
    if papers.exists():
        add("papers.csv", "OK", f"{count_csv_rows(papers)} sampled papers (already in the repository)")
    elif complete:
        out = _quiet(evalset.main, ["sample", "--sections", str(sec), "--corpus", str(corpus),
                                    "--out", str(papers), "--n", str(n_papers)])
        if papers.exists():
            add("papers.csv", "NEW", "created: download data/eval/papers.csv and commit it to GitHub")
        else:
            add("papers.csv", "FAIL", out.strip().splitlines()[-1] if out.strip() else "could not sample")
    else:
        add("papers.csv", "SKIP", "needs a complete sections.jsonl")

    questions = repo / "data" / "eval" / "questions.csv"
    if questions.exists() and papers.exists() and complete:
        out = _quiet(evalset.main, ["check", "--questions", str(questions), "--papers", str(papers),
                                    "--sections", str(sec)])
        print(out.rstrip())
        m = re.search(r"(\d+) errors, (\d+) warnings", out)
        add("questions", "OK" if m and m.group(1) == "0" else "WARN", m.group(0) if m else "see output above")
    else:
        add("questions", "SKIP", "no data/eval/questions.csv yet")

    if do_backup and drive_root.exists():
        add("backup", "OK", back_up(repo, drive_root, complete))
    else:
        add("backup", "SKIP", "Google Drive is not mounted" if not drive_root.exists() else "disabled")
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parse", action="store_true", help="download and parse papers if sections.jsonl is incomplete")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--no-tests", action="store_true")
    args = ap.parse_args(argv)
    results = run_session(parse=args.parse, do_backup=not args.no_backup, run_tests=not args.no_tests)
    statuses = {s for _, s, _ in results}
    print()
    if "FAIL" in statuses:
        print("Fix the FAIL lines first.")
    elif any(step == "sections.jsonl" and s == "WARN" for step, s, _ in results):
        print("Next: run this cell again with --parse in the last line.")
    elif "NEW" in statuses:
        print("Next: download data/eval/papers.csv from the file panel and commit it to GitHub.")
    else:
        print("Everything is in place.")


if __name__ == "__main__":
    main()
