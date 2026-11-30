"""Exercise the benchmark wrapper with the real PR #21 strategy and no LLM."""

import pytest
from mellea import MelleaSession, SimpleContext

from grounded_qa.benchmark_run import ResponseError
from grounded_qa.schemas import Answer, Passage
from grounded_qa.team_grounding import build
from test_repair import ScriptedBackend, response

PASSAGES = (Passage(id="p1", doc="policy.md", text="The appeal deadline is ten working days."),)
GOOD = Answer(text="Ten working days", citation_id="p1", quote="ten working days", found=True)
BAD = GOOD.model_copy(update={"quote": "Ten working days"})


def run(*outputs):
    backend = ScriptedBackend([response(value) for value in outputs])
    with MelleaSession(backend, SimpleContext()) as session:
        result = build(session)("When is the appeal deadline?", PASSAGES)
    return result, backend


def test_team_adapter_observes_actual_repair_and_selected_response():
    result, backend = run(BAD, GOOD, True)
    assert result.answer == GOOD
    assert result.raw_response == response(GOOD)
    assert [a["validation"] for a in result.attempts] == ["invalid_citation", "supported"]
    assert [a["judge_used"] for a in result.attempts] == [False, True]
    assert result.attempts[-1]["outcome"] == "supported"
    assert "quote must be copied word for word" in " ".join(backend.prompts[1]["requirements"])


def test_team_adapter_separates_exhaustion_and_early_model_refusal():
    exhausted, _ = run(BAD, BAD, BAD)
    refused, _ = run(Answer.not_found())
    assert exhausted.answer == refused.answer == Answer.not_found()
    assert exhausted.raw_response == response(BAD)
    assert len(exhausted.attempts) == 3 and exhausted.attempts[-1]["outcome"] == "exhausted"
    assert len(refused.attempts) == 1 and refused.attempts[-1]["outcome"] == "model_refusal"


def test_team_adapter_treats_a_failed_retry_as_a_technical_error():
    with pytest.raises(ResponseError) as failure:
        run(BAD)
    assert failure.value.attempts[-1]["outcome"] == "technical_error"


def test_team_adapter_records_judge_failure():
    with pytest.raises(ResponseError) as failure:
        run(GOOD)
    assert failure.value.attempts[-1]["validation"] == "judge_error"
