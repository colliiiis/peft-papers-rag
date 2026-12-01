import pytest

from peft_rag.arxiv_meta import (
    OaiError,
    arxiv_id_from_url,
    build_query,
    license_class,
    parse_atom,
    parse_oai_record,
)
 
# Real response from oaipmh.arxiv.org (GetRecord, metadataPrefix=arXiv), abstract shortened.
OAI_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
  <responseDate>2026-11-24T20:59:01Z</responseDate>
  <GetRecord><record>
    <header><identifier>oai:arXiv.org:0804.2273</identifier><datestamp>2008-04-16</datestamp></header>
    <metadata>
      <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
        <id>0804.2273</id>
        <created>2008-04-14</created>
        <title>Object Re-Use &amp; Exchange: A Resource-Centric Approach</title>
        <categories>cs.DL cs.NI</categories>
        <license>http://creativecommons.org/licenses/by/3.0/</license>
        <abstract>  The OAI Object Reuse and Exchange (OAI-ORE) framework recasts things.</abstract>
      </arXiv>
    </metadata>
  </record></GetRecord>
</OAI-PMH>"""

# Hand-written sample following the documented Atom format of the arXiv search API.
ATOM_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2106.09685v2</id>
    <published>2021-06-17T01:37:35Z</published>
    <title>LoRA: Low-Rank Adaptation of Large Language
  Models</title>
  </entry>
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_1234</id>
    <title>Error</title>
  </entry>
</feed>"""

OAI_ERROR = """<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
  <error code="idDoesNotExist">no such record</error>
</OAI-PMH>"""


def test_parse_oai_record():
    rec = parse_oai_record(OAI_SAMPLE)
    assert rec["id"] == "0804.2273"
    assert rec["title"] == "Object Re-Use & Exchange: A Resource-Centric Approach"
    assert rec["categories"] == ["cs.DL", "cs.NI"]
    assert rec["license"] == "http://creativecommons.org/licenses/by/3.0/"


def test_oai_error_raises():
    with pytest.raises(OaiError):
        parse_oai_record(OAI_ERROR)


def test_parse_atom_strips_version_and_skips_errors():
    items = parse_atom(ATOM_SAMPLE)
    assert [i["id"] for i in items] == ["2106.09685"]
    assert items[0]["title"] == "LoRA: Low-Rank Adaptation of Large Language Models"


def test_arxiv_id_old_style():
    assert arxiv_id_from_url("http://arxiv.org/abs/cs/0112017v2") == "cs/0112017"


def test_build_query():
    q = build_query(["LoRA", "prefix tuning"], ["cs.CL"])
    assert q == '(abs:"LoRA" OR abs:"prefix tuning") AND (cat:cs.CL)'


@pytest.mark.parametrize(
    "lic,expected",
    [
        (None, "unknown"),
        ("http://arxiv.org/licenses/nonexclusive-distrib/1.0/", "arxiv-default"),
        ("http://creativecommons.org/licenses/by/4.0/", "cc-open"),
        ("http://creativecommons.org/licenses/by-sa/4.0/", "cc-open"),
        ("http://creativecommons.org/licenses/by-nc-sa/4.0/", "cc-restricted"),
        ("http://creativecommons.org/publicdomain/zero/1.0/", "cc-open"),
        ("http://example.com/custom", "other"),
    ],
)
def test_license_class(lic, expected):
    assert license_class(lic) == expected
