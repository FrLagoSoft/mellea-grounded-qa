"""Exercise real Mellea generation, validation, and refusal wiring offline."""
import json

import pytest
from mellea import MelleaSession, SimpleContext
from mellea.backends.dummy import DummyBackend
from mellea.core.base import GenerateLog

from grounded_qa.answer import answer
from grounded_qa.grounding import grounding_args
from grounded_qa.schemas import Answer, Passage


class ScriptedBackend(DummyBackend):
    """Accept schemas but supply fixed JSON, leaving Mellea to parse and validate."""

    async def _generate_from_context(self, action, ctx, *, format=None, **kwargs):
        output, updated_context = await super()._generate_from_context(
            action, ctx, format=None, **kwargs
        )
        # Match the parsed representation and generation metadata real backends supply.
        output.parsed_repr = action.parse(output)
        output._generate_log = GenerateLog()
        return output, updated_context


PASSAGES = [Passage(id="course-1", doc="course.docx", text="COP 3530 has 3 credits.")]
CANDIDATE = Answer(text="3", citation_id="course-1", quote="3 credits", found=True)


@pytest.mark.parametrize("supported", [True, False])
def test_full_generation_to_semantic_verdict_to_answer(supported):
    backend = ScriptedBackend([
        json.dumps({"result": CANDIDATE.model_dump()}),
        json.dumps({"result": supported}),
    ])
    with MelleaSession(backend, SimpleContext()) as session:
        result = answer("How many credits is COP 3530?", PASSAGES, session,
                        **grounding_args("How many credits is COP 3530?", PASSAGES, session))
        assert result == (CANDIDATE if supported else Answer.not_found())
        assert backend.idx == 2  # one candidate plus one judge, no retry


def test_full_pipeline_rejects_bad_citation_without_judge():
    candidate = CANDIDATE.model_copy(update={"citation_id": "invented"})
    backend = ScriptedBackend([json.dumps({"result": candidate.model_dump()})])
    with MelleaSession(backend, SimpleContext()) as session:
        result = answer("Credits?", PASSAGES, session,
                        **grounding_args("Credits?", PASSAGES, session))
        assert result == Answer.not_found()
        assert backend.idx == 1


def test_full_pipeline_keeps_model_refusal_without_judge():
    backend = ScriptedBackend([json.dumps({"result": Answer.not_found().model_dump()})])
    with MelleaSession(backend, SimpleContext()) as session:
        result = answer("Instructor?", PASSAGES, session,
                        **grounding_args("Instructor?", PASSAGES, session))
        assert result == Answer.not_found()
        assert backend.idx == 1


def test_full_pipeline_never_returns_candidate_when_judge_errors():
    # No second response: the semantic judge encounters a backend failure.
    backend = ScriptedBackend([json.dumps({"result": CANDIDATE.model_dump()})])
    with MelleaSession(backend, SimpleContext()) as session:
        try:
            result = answer("Credits?", PASSAGES, session,
                            **grounding_args("Credits?", PASSAGES, session))
        except Exception as error:
            assert "DummyBackend expected no more" in str(error)
        else:
            # Some Mellea validation paths record errors as failed verdicts.
            assert result == Answer.not_found()
