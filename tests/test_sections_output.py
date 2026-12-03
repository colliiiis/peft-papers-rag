import json

from peft_rag import sections


def test_partial_run_does_not_overwrite_the_full_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "c.jsonl").write_text(json.dumps({"id": "1111.11111"}) + "\n" + json.dumps({"id": "2222.22222"}) + "\n",
                                      encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "1111.11111.404").touch()
    (cache / "2222.22222.404").touch()

    sections.main(["--candidates", "c.jsonl", "--cache", "cache", "--limit", "1"])
    assert (tmp_path / "data/processed/sections_sample.jsonl").exists()
    assert not (tmp_path / "data/processed/sections.jsonl").exists()

    sections.main(["--candidates", "c.jsonl", "--cache", "cache", "--limit", "0"])
    full = (tmp_path / "data/processed/sections.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(full) == 2
