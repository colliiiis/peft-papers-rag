"""Schema and validation for the evaluation question set (JSONL, one item per line)."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

LANGS = {"ru", "en"}
TYPES = {"factoid", "numeric", "multi_hop", "unanswerable"}
SPLITS = {"dev", "test"}


@dataclass
class QAItem:
    id: str
    lang: str
    question: str
    type: str
    split: str
    gold_docs: list[str] = field(default_factory=list)      # arXiv ids
    gold_sections: list[str] = field(default_factory=list)  # e.g. "2310.00000:4.2"
    answer: str | None = None                                # None only for unanswerable
    base_id: str = ""                                        # shared by the RU and EN version of a question
    evidence: str | None = None                              # short verbatim snippet from the gold section
    source: str = ""                                         # "human" or "llm_edited"

    def validate(self) -> list[str]:
        errors = []
        if self.lang not in LANGS:
            errors.append(f"{self.id}: bad lang {self.lang!r}")
        if self.type not in TYPES:
            errors.append(f"{self.id}: bad type {self.type!r}")
        if self.split not in SPLITS:
            errors.append(f"{self.id}: bad split {self.split!r}")
        if not self.question.strip():
            errors.append(f"{self.id}: empty question")
        if self.type == "unanswerable":
            if self.gold_docs or self.answer:
                errors.append(f"{self.id}: unanswerable items must have no gold docs/answer")
        else:
            if not self.gold_docs:
                errors.append(f"{self.id}: answerable item needs gold_docs")
            if not self.answer:
                errors.append(f"{self.id}: answerable item needs an answer")
        return errors


def load_items(path: str | Path) -> list[QAItem]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(QAItem(**json.loads(line)))
    return items


def validate_items(items: list[QAItem]) -> list[str]:
    errors = []
    ids = Counter(i.id for i in items)
    errors += [f"duplicate id: {k}" for k, v in ids.items() if v > 1]
    for item in items:
        errors += item.validate()
    return errors
