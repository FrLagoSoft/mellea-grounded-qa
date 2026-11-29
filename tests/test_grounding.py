"""Offline tests for issue #11 (no model needed)."""
import asyncio
import inspect
from unittest.mock import AsyncMock

import pytest

from mellea import RejectionSamplingStrategy

from grounded_qa import grounding
from grounded_qa.grounding import RefuseIfUngrounded, citation_problem, grounding_args, grounding_requirement
from grounded_qa.schemas import Answer, Passage

PASSAGES = [Passage(id="a-1", doc="a.docx", text="Number of Credits: 3\nSubject Area: Programming")]


class _Output:  # stands in for the model output Mellea hands a validator
    def __init__(self, parsed_repr):
        self.parsed_repr = parsed_repr


class _Ctx:  # stands in for a Mellea Context
    def __init__(self, parsed_repr):
        self._output = _Output(parsed_repr)

    def last_output(self):
        return self._output


def _run_requirement(parsed_repr):
    req = grounding_requirement("How many credits?", PASSAGES, backend=None)  # these cases never reach the judge
    return asyncio.run(req.validation_fn(_Ctx(parsed_repr)))


class _SamplingResult:  # stands in for Mellea's SamplingResult
    def __init__(self, success, parsed_repr):
        self.success = success
        self.result = _Output(parsed_repr)


def _run_strategy(monkeypatch, success, parsed_repr):
    async def fake_sample(self, *args, **kwargs):  # skip the model: pretend the check passed or failed
        return _SamplingResult(success, parsed_repr)

    monkeypatch.setattr(RejectionSamplingStrategy, "_sample", fake_sample)
    return asyncio.run(RefuseIfUngrounded()._sample()).result.parsed_repr


def test_real_citation_passes():
    a = Answer(text="3", citation_id="a-1", quote="Number of Credits: 3", found=True)
    assert citation_problem(a, PASSAGES) is None


def test_altered_case_and_line_breaks_are_not_verbatim():
    a = Answer(text="3", citation_id="a-1", quote="credits: 3 subject area", found=True)
    assert citation_problem(a, PASSAGES) is not None


def test_added_punctuation_is_not_verbatim():
    a = Answer(text="3", citation_id="a-1", quote="Number of Credits: 3?", found=True)
    assert citation_problem(a, PASSAGES) is not None


def test_unknown_citation_id_fails():
    a = Answer(text="3", citation_id="a-9", quote="Number of Credits: 3", found=True)
    assert "a-1" in citation_problem(a, PASSAGES)


def test_made_up_quote_fails():
    a = Answer(text="4", citation_id="a-1", quote="Number of Credits: 4", found=True)
    assert citation_problem(a, PASSAGES) is not None


def test_missing_or_blank_quote_fails():
    for quote in [None, "", "   "]:
        a = Answer(text="3", citation_id="a-1", quote=quote, found=True)
        assert citation_problem(a, PASSAGES) is not None


def test_refusal_passes():
    assert citation_problem(Answer.not_found(), PASSAGES) is None


def test_requirement_fails_bad_citation_before_the_judge():
    result = _run_requirement(Answer(text="x", citation_id="a-9", quote="x", found=True))
    assert not result and "citation_id" in result.reason


def test_requirement_passes_refusal_before_the_judge():
    assert _run_requirement(Answer.not_found())


def test_requirement_fails_output_that_is_not_an_answer():
    result = _run_requirement('{"result": "not parsed"}')
    assert not result and "not a valid Answer" in result.reason


def test_unsupported_answer_is_rejected(monkeypatch):
    made_up = Answer(text="3", citation_id="a-1", quote="Number of Credits: 3", found=True)
    assert _run_strategy(monkeypatch, success=False, parsed_repr=made_up) == Answer.not_found()


def test_supported_answer_is_kept(monkeypatch):
    good = Answer(text="3", citation_id="a-1", quote="Number of Credits: 3", found=True)
    assert _run_strategy(monkeypatch, success=True, parsed_repr=good) == good


def test_strategy_checks_once():
    assert RefuseIfUngrounded().loop_budget == 1


def test_mellea_still_calls_the_method_we_override():
    # RefuseIfUngrounded relies on Mellea 0.9.0's sample() calling _sample();
    # if a Mellea upgrade changes that, this fails instead of letting answers through
    assert "self._sample(" in inspect.getsource(RejectionSamplingStrategy.sample)


def test_grounding_args_fills_both_arguments():
    class _Session:  # stands in for a MelleaSession
        backend = None

    args = grounding_args("How many credits?", PASSAGES, _Session())
    assert len(args["requirements"]) == 1 and isinstance(args["strategy"], RefuseIfUngrounded)


def test_duplicate_ids_rejected_before_judge(monkeypatch):
    judge = AsyncMock()
    monkeypatch.setattr(grounding, "passage_states_answer", judge)
    passages = [Passage(id="same", doc="first", text="Credits: 4"),
                Passage(id="same", doc="second", text="Credits: 3")]
    candidate = Answer(text="3", citation_id="same", quote="Credits: 3", found=True)
    requirement = grounding_requirement("Credits?", passages, backend=None)
    result = asyncio.run(requirement.validation_fn(_Ctx(candidate)))
    assert not result and "duplicate passage ID" in result.reason
    judge.assert_not_awaited()


@pytest.mark.parametrize("supported", [True, False])
def test_semantic_verdict_reaches_requirement(monkeypatch, supported):
    judge = AsyncMock(return_value=(supported, None))
    monkeypatch.setattr(grounding, "passage_states_answer", judge)
    candidate = Answer(text="3", citation_id="a-1", quote="Number of Credits: 3", found=True)
    backend = object()
    requirement = grounding_requirement("How many credits?", PASSAGES, backend)
    result = asyncio.run(requirement.validation_fn(_Ctx(candidate)))
    assert bool(result) is supported
    judge.assert_awaited_once()
    arguments = judge.await_args.kwargs
    assert arguments["backend"] is backend
    assert arguments["question"] == "How many credits?"
    assert arguments["passage"] == PASSAGES[0].text
    assert arguments["answer"] == candidate.text
    assert arguments["context"].last_output() is None


def test_judge_error_is_not_an_acceptance(monkeypatch):
    monkeypatch.setattr(grounding, "passage_states_answer",
                        AsyncMock(side_effect=RuntimeError("Judge unavailable")))
    candidate = Answer(text="3", citation_id="a-1", quote="Number of Credits: 3", found=True)
    requirement = grounding_requirement("Credits?", PASSAGES, backend=None)
    with pytest.raises(RuntimeError, match="Judge unavailable"):
        asyncio.run(requirement.validation_fn(_Ctx(candidate)))


@pytest.mark.parametrize("updates", [{"text": " "}, {"citation_id": None}, {"quote": "\t"}])
def test_incomplete_success_is_rejected(updates):
    candidate = Answer(text="3", citation_id="a-1", quote="Number of Credits: 3", found=True)
    assert citation_problem(candidate.model_copy(update=updates), PASSAGES) is not None


def test_verbatim_quote_can_span_lines():
    candidate = Answer(text="3", citation_id="a-1",
                       quote="Credits: 3\nSubject Area", found=True)
    assert citation_problem(candidate, PASSAGES) is None
