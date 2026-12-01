from pathlib import Path

from peft_rag.schema import QAItem, load_items, validate_items

EXAMPLE = Path(__file__).parents[1] / "data" / "eval" / "example_format.jsonl"


def test_example_file_is_valid():
    items = load_items(EXAMPLE)
    assert len(items) == 2
    assert validate_items(items) == []


def test_answerable_needs_gold_and_answer():
    bad = QAItem(id="a", lang="en", question="q", type="factoid", split="dev")
    assert len(bad.validate()) == 2


def test_unanswerable_must_be_empty():
    bad = QAItem(id="b", lang="en", question="q", type="unanswerable", split="test",
                 gold_docs=["x"], answer="y")
    assert bad.validate()


def test_duplicate_ids_detected():
    a = QAItem(id="c", lang="en", question="q", type="unanswerable", split="dev")
    assert any("duplicate" in e for e in validate_items([a, a]))
 
