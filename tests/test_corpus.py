import csv
import json

import pytest

from peft_rag.corpus import arxiv_year, classify, main


def rec(id_, title, abstract="", lic="cc-open"):
    return {"id": id_, "title": title, "abstract": abstract, "license_class": lic}


def test_arxiv_year_uses_identifier():
    assert arxiv_year("2402.11896") == 2024
    assert arxiv_year("1810.04805") == 2018
    assert arxiv_year("cs/0112017") == 2001
    assert arxiv_year("weird") is None


def test_title_term_is_kept_automatically():
    assert classify(rec("2605.08177", "Echo-LoRA: Parameter-Efficient Fine-Tuning via Injection"))["tier"] == "A"


def test_core_method_without_title_term_needs_several_abstract_terms():
    abstract = ("Low-rank adaptation (LoRA) is a popular parameter-efficient method; "
                "unlike adapters we initialise with singular vectors.")
    r = classify(rec("2404.02948", "PiSSA: Principal Singular Values and Singular Vectors Adaptation", abstract))
    assert r["tier"] == "A2"


def test_pure_speech_paper_is_out_of_scope():
    r = classify(rec("2312.08079", "Extending Whisper with prompt tuning to target-speaker ASR",
                     "Prompt tuning for speech recognition."))
    assert r["tier"] == "drop" and r["reason"] == "non_text_domain"


def test_vision_language_paper_goes_to_review():
    r = classify(rec("2505.00001", "LoRA for Vision-Language Models",
                     "We adapt vision-language models to images with LoRA; the language model stays frozen."))
    assert r["tier"] == "B" and r["flags"] == ["vision"]


def test_mixed_abstract_goes_to_review():
    r = classify(rec("2505.00002", "Adapters for Class-Incremental Learning",
                     "Adapters on a pre-trained ViT for image classification and video segmentation; text prompts help."))
    assert r["tier"] == "B" and r["reason"] == "mixed_domain"


def test_hate_speech_is_not_a_speech_modality():
    r = classify(rec("2510.16985", "Parameter-Efficient Fine-Tuning for Bengali Hate Speech Detection",
                     "We compare LoRA and QLoRA on text classification with LLMs."))
    assert r["tier"] == "A" and r["flags"] == []


def test_text_to_image_is_not_a_text_signal():
    r = classify(rec("2412.02352", "LoRA Diffusion: Zero-Shot LoRA Synthesis",
                     "LoRA personalises text-to-image diffusion models."))
    assert r["tier"] == "drop" and r["reason"] == "non_text_domain"


def test_drop_rules():
    assert classify(rec("1810.00001", "Adapters for BERT", ""))["reason"] == "before_2019"
    radio = classify(rec("2301.00001", "LoRa networks", "LoRaWAN devices for IoT deployments."))
    assert radio["reason"] == "lora_radio"
    assert classify(rec("2301.00002", "Sexism detection", "We fine-tune with LoRA."))["reason"] == "weak_signal"
    assert classify(rec("2301.00003", "Graph networks", "Nothing relevant."))["reason"] == "no_peft_terms"


def _write_scored(path):
    rows = [
        {"id": "2401.00001", "title": "A", "abstract": "", "year": 2024, "license_class": "cc-open", "tier": "A",
         "reason": "title_term", "title_terms": ["lora"], "abstract_terms": [], "flags": []},
        {"id": "2401.00002", "title": "B1", "abstract": "", "year": 2024, "license_class": "arxiv-default",
         "tier": "B", "reason": "few_abstract_terms", "title_terms": [], "abstract_terms": ["lora", "adapter"],
         "flags": []},
        {"id": "2401.00003", "title": "B2", "abstract": "", "year": 2024, "license_class": "cc-open", "tier": "B",
         "reason": "off_domain_title", "title_terms": ["lora"], "abstract_terms": [], "flags": ["image"]},
        {"id": "2401.00004", "title": "D", "abstract": "", "year": 2024, "license_class": "cc-open", "tier": "drop",
         "reason": "no_peft_terms", "title_terms": [], "abstract_terms": [], "flags": []},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_build_writes_explicit_corpus(tmp_path):
    scored = tmp_path / "scored.jsonl"
    _write_scored(scored)
    out = tmp_path / "corpus"
    main(["build", "--scored", str(scored), "--out-dir", str(out), "--keep", "2401.00002", "--reviewed", "10"])
    rows = list(csv.DictReader((out / "corpus.csv").open(encoding="utf-8")))
    assert [r["id"] for r in rows] == ["2401.00001", "2401.00002"]
    assert [r["decision"] for r in rows] == ["auto", "manual_keep"]
    decisions = json.loads((out / "review_decisions.json").read_text(encoding="utf-8"))
    assert decisions["kept_after_review"] == ["2401.00002"]


def test_build_accepts_overrides_and_ignores_already_kept(tmp_path, capsys):
    scored = tmp_path / "scored.jsonl"
    _write_scored(scored)
    out = tmp_path / "corpus"
    main(["build", "--scored", str(scored), "--out-dir", str(out), "--keep", "2401.00001,2401.00004"])
    rows = list(csv.DictReader((out / "corpus.csv").open(encoding="utf-8")))
    assert [(r["id"], r["decision"]) for r in rows] == [("2401.00001", "auto"), ("2401.00004", "manual_keep")]
    assert "already included automatically" in capsys.readouterr().out


def test_build_rejects_unknown_ids(tmp_path):
    scored = tmp_path / "scored.jsonl"
    _write_scored(scored)
    with pytest.raises(SystemExit):
        main(["build", "--scored", str(scored), "--out-dir", str(tmp_path / "c"), "--keep", "9999.99999"])


def test_build_caps_with_seeded_sampling(tmp_path):
    scored = tmp_path / "scored.jsonl"
    _write_scored(scored)
    main(["build", "--scored", str(scored), "--out-dir", str(tmp_path / "c1"), "--keep", "2401.00002,2401.00003",
          "--max", "2"])
    main(["build", "--scored", str(scored), "--out-dir", str(tmp_path / "c2"), "--keep", "2401.00002,2401.00003",
          "--max", "2"])
    a = (tmp_path / "c1" / "corpus.csv").read_text(encoding="utf-8")
    b = (tmp_path / "c2" / "corpus.csv").read_text(encoding="utf-8")
    assert a == b and len(a.strip().splitlines()) == 3


def test_audit_prints_only_kept_papers(tmp_path, capsys):
    scored = tmp_path / "scored.jsonl"
    _write_scored(scored)
    main(["audit", "--scored", str(scored), "--n", "10"])
    out = capsys.readouterr().out
    assert "2401.00001" in out and "2401.00002" not in out and "2401.00004" not in out


def test_time_series_paper_is_out_of_scope():
    r = classify(rec("2506.00630", "Probabilistic Forecasting for Building Energy Systems using Time-Series Foundation Models",
                     "We apply LoRA, a parameter-efficient adapter method, to time-series foundation models."))
    assert r["tier"] == "drop" and r["reason"] == "non_text_domain"


def test_single_stray_word_does_not_send_a_general_lora_paper_to_review():
    r = classify(rec("2409.14396", "Flat-LoRA: Low-Rank Adaptation over a Flat Loss Landscape",
                     "Fine-tuning large-scale pre-trained models is expensive. LoRA helps; we test on image classification."))
    assert r["tier"] == "A" and r["nontext_terms"] == ["image"]


def test_3d_title_goes_to_review():
    r = classify(rec("2503.18368", "MoST: Efficient Monarch Sparse Tuning for 3D Representation Learning",
                     "The first reparameterization-based parameter-efficient fine-tuning (PEFT) method for 3D; "
                     "unlike adapter-based and prompt-tuning methods it uses Monarch matrices."))
    assert r["tier"] == "B" and r["flags"] == ["3d"]


def test_build_can_exclude_an_automatically_kept_paper(tmp_path):
    scored = tmp_path / "scored.jsonl"
    _write_scored(scored)
    out = tmp_path / "corpus"
    main(["build", "--scored", str(scored), "--out-dir", str(out), "--keep", "2401.00002", "--exclude", "2401.00001"])
    rows = list(csv.DictReader((out / "corpus.csv").open(encoding="utf-8")))
    assert [r["id"] for r in rows] == ["2401.00002"]
    decisions = json.loads((out / "review_decisions.json").read_text(encoding="utf-8"))
    assert decisions["excluded_manually"] == ["2401.00001"]
 
