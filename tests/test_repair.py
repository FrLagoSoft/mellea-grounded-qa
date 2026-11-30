"""Issue #12: exercise the real Mellea sampling loop with scripted responses."""
import json

import pytest
from mellea import MelleaSession, SimpleContext
from mellea.backends.dummy import DummyBackend
from mellea.core.base import GenerateLog

from grounded_qa.repair import RepairOrRefuse, repair_answer
from grounded_qa.schemas import Answer, Passage


class ScriptedBackend(DummyBackend):
    async def _generate_from_context(self, action, ctx, *, format=None, **kwargs):
        if not hasattr(self, "prompts"):
            self.prompts = []
        self.prompts.append(action.format_for_llm().args)
        output, updated = await super()._generate_from_context(action, ctx, format=None, **kwargs)
        output.parsed_repr = action.parse(output)
        output._generate_log = GenerateLog()
        return output, updated


PASSAGES = [Passage(id="course-1", doc="course.docx", text="COP 3530 has 3 credits.")]
GOOD = Answer(text="3", citation_id="course-1", quote="3 credits", found=True)
BAD_ID = GOOD.model_copy(update={"citation_id": "invented"})
BAD_CLAIM = GOOD.model_copy(update={"text": "Professor Invented teaches COP 3530."})


def response(value):
    return json.dumps({"result": value.model_dump() if isinstance(value, Answer) else value})


def run(responses, *, loop_budget=3, question="How many credits is COP 3530?"):
    backend = ScriptedBackend([response(value) for value in responses])
    with MelleaSession(backend, SimpleContext()) as session:
        result = repair_answer(question, PASSAGES, session, loop_budget=loop_budget)
    return result, backend


def test_first_supported_answer_stops_immediately():
    result, backend = run([GOOD, True])
    assert result == GOOD and backend.idx == 2


def test_bad_citation_repairs_to_supported_answer_with_feedback():
    result, backend = run([BAD_ID, GOOD, True])
    assert result == GOOD and backend.idx == 3
    feedback = "\n".join(backend.prompts[1]["requirements"])
    assert "invented" in feedback and "citation_id must be" in feedback
    assert backend.prompts[0]["requirements"] == []  # original action wasn't mutated


def test_semantic_failure_repairs_to_supported_answer():
    result, backend = run([BAD_CLAIM, False, GOOD, True])
    assert result == GOOD and backend.idx == 4
    feedback = "\n".join(backend.prompts[2]["requirements"])
    assert "does not directly state" in feedback


@pytest.mark.parametrize("budget", [1, 2, 3])
def test_budget_exhaustion_refuses_at_exact_limit(budget):
    result, backend = run([BAD_ID] * budget, loop_budget=budget)
    assert result == Answer.not_found() and backend.idx == budget


def test_unanswerable_candidates_fail_semantic_check_then_refuse():
    result, backend = run([BAD_CLAIM, False] * 3, question="Who teaches COP 3530?")
    assert result == Answer.not_found() and backend.idx == 6


def test_valid_refusal_stops_without_judge_or_remaining_attempts():
    result, backend = run([Answer.not_found()])
    assert result == Answer.not_found() and backend.idx == 1


def test_repair_can_choose_refusal():
    result, backend = run([BAD_CLAIM, False, Answer.not_found()])
    assert result == Answer.not_found() and backend.idx == 3


def test_success_on_final_attempt_is_kept():
    result, backend = run([BAD_ID, BAD_ID, GOOD, True])
    assert result == GOOD and backend.idx == 4


@pytest.mark.parametrize("budget", [0, -1, 1.5, True, "3", None])
def test_invalid_budget_rejected(budget):
    with pytest.raises(ValueError, match="positive integer"):
        RepairOrRefuse(loop_budget=budget)


def test_judge_backend_error_does_not_return_candidate():
    with pytest.raises(Exception, match="DummyBackend expected no more"):
        run([GOOD])  # judge has no response available


def test_rejected_candidate_and_specific_reason_are_logged(caplog):
    run([BAD_ID, GOOD, True])
    assert "Grounding rejected candidate" in caplog.text
    assert "invented" in caplog.text
    assert "citation_id must be" in caplog.text


def test_live_checker_detects_false_refusal_and_invention():
    from grounded_qa.check_repair import acceptance_problem

    assert "False refusal" in acceptance_problem(Answer.not_found(), PASSAGES, "course-1", ("3",))
    assert acceptance_problem(BAD_CLAIM, PASSAGES, None, ()) is not None
    assert acceptance_problem(Answer.not_found(), PASSAGES, None, ()) is None
    assert acceptance_problem(GOOD, PASSAGES, "course-1", ("3",)) is None
    assert acceptance_problem(GOOD.model_copy(update={"text": "30"}), PASSAGES,
                              "course-1", ("3",)) is not None
