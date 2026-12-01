import json

from peft_rag import arxiv_meta


def test_rerun_appends_and_never_overwrites(tmp_path, monkeypatch):
    out = tmp_path / "cand.jsonl"
    old = {"id": "1.1", "title": "old", "license": None, "license_class": "unknown"}
    out.write_text(json.dumps(old) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        arxiv_meta, "search_candidates",
        lambda n, **kw: [{"id": "1.1", "title": "old"}, {"id": "2.2", "title": "new"}],
    )
    fetched = []

    def fake_fetch(arxiv_id):
        fetched.append(arxiv_id)
        return {"id": arxiv_id, "title": "t", "license": "http://creativecommons.org/licenses/by/4.0/"}

    monkeypatch.setattr(arxiv_meta, "fetch_record", fake_fetch)
    arxiv_meta.main(["--out", str(out), "--max", "2"])

    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert lines[0] == old                      # existing record is untouched
    assert [r["id"] for r in lines] == ["1.1", "2.2"]
    assert fetched == ["2.2"]                   # no repeated requests for known ids
    assert lines[1]["license_class"] == "cc-open"
 
