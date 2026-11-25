"""Offline tests for issue #10 (no model needed)."""
from grounded_qa.answer import format_passages
from grounded_qa.fixtures import load_fixture_passages
from grounded_qa.schemas import NOT_FOUND, Answer, Passage


def test_fixtures_load_with_unique_ids():
    passages = load_fixture_passages()
    assert len(passages) == 3
    assert len({p.id for p in passages}) == 3


def test_format_passages_puts_id_first():
    text = format_passages([Passage(id="a-1", doc="a.docx", text="hello")])
    assert text == "[a-1] hello"


def test_not_found_has_no_citation():
    a = Answer.not_found()
    assert a.text == NOT_FOUND and a.found is False
    assert a.citation_id is None and a.quote is None


def test_from_retriever_builds_stable_id():
    hit = {"file": "COP_3530.docx", "chunk_id": 2, "distance": 0.3, "text": "x"}
    p = Passage.from_retriever(hit)
    assert p.id == "COP_3530.docx-2" and p.doc == "COP_3530.docx"