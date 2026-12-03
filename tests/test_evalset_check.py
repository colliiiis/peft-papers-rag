import csv
import json

from peft_rag.evalset import REQUIRED, check_questions, hash_split, main, norm
from peft_rag.schema import load_items, validate_items

PAPERS = {"2401.00001": {"split": "dev"}, "2401.00002": {"split": "test"}}
SECTIONS = {
    "2401.00001": {
        "3": {"n_chars": 0, "text": ""},
        "3.1": {"n_chars": 90, "text": "Prefix-tuning prepends learnable vectors to the keys and values of every transformer layer."},
        "4": {"n_chars": 60, "text": "We train with a learning rate of 3e-3 for two epochs."},
    },
    "2401.00002": {"2": {"n_chars": 40, "text": "LoRA adds low-rank matrices to frozen weights."}},
}


def row(**kw):
    base = {k: "" for k in REQUIRED}
    base.update({"base_id": "b001", "lang": "en", "type": "factoid", "source": "human", "paper": "2401.00001",
                 "section": "3.1", "question": "How does the method inject trainable context into attention?",
                 "answer": "By prepending learnable vectors", "evidence": "prepends learnable vectors to the keys"})
    base.update(kw)
    return base


def pair(**kw):
    ru = {"lang": "ru", "question": "Как метод добавляет обучаемый контекст во внимание?"}
    return [row(**kw), row(**{**ru, **kw, "question": ru["question"], "lang": "ru"})]


def run(rows):
    return check_questions(rows, PAPERS, SECTIONS)


def test_valid_pair_passes_and_inherits_the_paper_split():
    items, errors, _warnings, stats = run(pair())
    assert errors == [] and len(items) == 2
    assert {i["split"] for i in items} == {"dev"}
    assert stats["by_type"]["factoid"] == "1/28"
    assert stats["mean_question_overlap"]["human"] < 0.5


def test_evidence_in_the_wrong_section_is_reported_with_a_hint():
    _, errors, _, _ = run(pair(section="4"))
    assert any("evidence not found in the gold section; found in 2401.00001:3.1" in e for e in errors)


def test_missing_russian_version_is_an_error():
    _, errors, _, _ = run([row()])
    assert any("missing the ru version" in e for e in errors)


def test_untranslated_russian_row_is_an_error():
    rows = pair()
    rows[1]["question"] = "How does the method inject trainable context into attention?"
    _, errors, _, _ = run(rows)
    assert any("no Cyrillic" in e for e in errors)


def test_empty_parent_heading_is_rejected():
    _, errors, _, _ = run(pair(section="3"))
    assert any("empty parent heading" in e for e in errors)


def test_unanswerable_must_be_empty_and_gets_a_stable_split():
    ok = pair(type="unanswerable", paper="", section="", answer="", evidence="")
    items, errors, _, _ = run(ok)
    assert errors == [] and items[0]["gold_docs"] == [] and items[0]["answer"] is None
    assert items[0]["split"] == hash_split("b001", 0.4)
    _, errors, _, _ = run(pair(type="unanswerable"))
    assert any("must leave paper" in e for e in errors)


def test_multi_hop_across_splits_is_rejected():
    rows = pair(type="multi_hop", paper="2401.00001;2401.00002", section="2401.00001:3.1;2401.00002:2")
    _, errors, _, _ = run(rows)
    assert any("different splits" in e for e in errors)


def test_ambiguous_section_for_several_papers():
    rows = pair(type="multi_hop", paper="2401.00001;2401.00002", section="3.1")
    _, errors, _, _ = run(rows)
    assert any("write sections as id:label" in e for e in errors)


def test_copied_question_triggers_an_overlap_warning():
    q = "Prefix-tuning prepends learnable vectors to the keys and values of every transformer layer?"
    _, _, warnings, _ = run(pair(question=q))
    assert any("paraphrased" in w for w in warnings)


def test_norm_ignores_punctuation_and_case():
    assert norm("Low-Rank  Adaptation, (LoRA)!") == "low rank adaptation lora"


def test_cli_writes_valid_jsonl(tmp_path):
    q, p, s = tmp_path / "q.csv", tmp_path / "papers.csv", tmp_path / "sections.jsonl"
    with q.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REQUIRED)
        w.writeheader()
        w.writerows(pair())
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split"])
        w.writerows([[k, v["split"]] for k, v in PAPERS.items()])
    s.write_text("\n".join(
        json.dumps({"id": pid, "status": "ok", "sections": [{"label": lab, **sec} for lab, sec in secs.items()]})
        for pid, secs in SECTIONS.items()) + "\n", encoding="utf-8")
    out = tmp_path / "questions.jsonl"
    main(["check", "--questions", str(q), "--papers", str(p), "--sections", str(s), "--write", str(out)])
    items = load_items(out)
    assert len(items) == 2 and validate_items(items) == []
    assert items[0].base_id == "b001" and items[0].evidence
