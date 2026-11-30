"""Issue #11: a grounding check, so an answer only stands if its passage states it.

Two checks, cheapest first:
  1. citation_problem(): plain Python. citation_id must be a real passage ID and
     quote must be copied word for word from that passage. Catches made-up IDs
     and made-up quotes without a model call.
  2. support_problem(): one judge call. Does the cited passage actually state the
     answer? Catches a real quote attached to a made-up answer.

grounding_requirement() wraps both as a Mellea Requirement, and
RefuseIfUngrounded turns a failed check into "not found in the sources", so
unsupported answers are rejected. grounding_args() builds both for answer():
    answer(q, passages, m, **grounding_args(q, passages, m))
Plain answer(q) is not checked.

Note: RefuseIfUngrounded and grounding_args() only exist because the check is
plugged into answer() from outside, through its requirements / strategy
arguments. If answer() ran the grounding check and refused on its own, neither
would be needed. Repairing before refusing is #12.

Run the demo (needs Ollama running with granite4.1:3b):
    python -m grounded_qa.grounding
"""
from __future__ import annotations

from mellea import (
    MelleaSession,
    RejectionSamplingStrategy,
    Requirement,
    SimpleContext,
    ValidationResult,
    generative,
)
from mellea.core import Backend, Context, MelleaLogger

from .answer import answer, make_session
from .fixtures import load_fixture_passages
from .schemas import Answer, Passage


@generative
async def passage_states_answer(question: str, passage: str, answer: str) -> bool:
    """Decide whether the passage directly states this answer to the question.

    First check the passage is about the exact thing the question asks about
    (the same course number, person, or item). If it is about something else,
    return false. Then return true only if the passage itself states the answer;
    return false if the answer is guessed, inferred, or adds facts the passage
    doesn't contain.
    """


def _check_citation(a: Answer, passages: list[Passage]) -> tuple[Passage | None, str | None]:
    """Resolve one unambiguous source and verify the returned quote exactly."""
    by_id: dict[str, Passage] = {}
    for passage in passages:
        if passage.id in by_id:
            return None, f"duplicate passage ID: {passage.id}"
        by_id[passage.id] = passage
    if not a.found:
        return None, None  # answer() normalizes refusals to Answer.not_found()
    if not a.text.strip():
        return None, "answer text must not be empty"
    if a.citation_id not in by_id:
        return None, f"citation_id must be one of the passage IDs: {', '.join(by_id)}"
    cited = by_id[a.citation_id]
    if not a.quote or not a.quote.strip() or a.quote not in cited.text:
        return None, f"quote must be copied word for word from passage {a.citation_id}"
    return cited, None


def citation_problem(a: Answer, passages: list[Passage]) -> str | None:
    """Check 1, no model: say what's wrong with the citation, or None if it holds up."""
    return _check_citation(a, passages)[1]


async def support_problem(question: str, a: Answer, passage: Passage, backend: Backend) -> str | None:
    """Check 2, one judge call: say so if the cited passage doesn't state the answer."""
    states_it, _ = await passage_states_answer(
        context=SimpleContext(),  # fresh context: the judge sees only this passage, not earlier turns
        backend=backend,
        question=question,
        passage=passage.text,
        answer=a.text,
    )
    if states_it:
        return None
    return f"passage {passage.id} does not directly state that answer; if no passage does, set found to false"


def _answer_under_check(ctx: Context) -> Answer | None:
    """The Answer being validated. Its raw JSON is wrapped as {"result": ...}, so use the parsed one."""
    parsed = getattr(ctx.last_output(), "parsed_repr", None)
    return parsed if isinstance(parsed, Answer) else None


def grounding_requirement(question: str, passages: list[Passage], backend: Backend) -> Requirement:
    """Both checks as one Requirement, built per question since it needs that question's passages."""

    async def validate(ctx: Context) -> ValidationResult:
        # async on purpose: Mellea runs validation on its own event loop, and the
        # judge call has to run on that same loop (a sync call from here would block it)
        a = _answer_under_check(ctx)
        if a is None:
            return ValidationResult(False, reason="output is not a valid Answer")
        cited, problem = _check_citation(a, passages)
        if problem is None and a.found:
            assert cited is not None
            problem = await support_problem(question, a, cited, backend)
        if problem is not None:
            MelleaLogger.get_logger().info(
                "Grounding rejected candidate: %s; reason: %s", a.model_dump_json(), problem
            )
        return ValidationResult(problem is None, reason=problem)  # reason is what a repair strategy shows the model

    return Requirement(
        "The cited passage must directly state the answer, and the quote must be copied from it.",
        validation_fn=validate,
        check_only=True,  # the prompt already asks for this; keep it the same as #10's
    )


class RefuseIfUngrounded(RejectionSamplingStrategy):
    """Check the answer once; if it fails, it becomes Answer.not_found().

    Mellea's own strategies hand back the first failed answer when every try
    fails; this one hands back the refusal instead, so unsupported answers are
    rejected. Not needed if answer() runs the grounding check itself (see the
    note at the top). #12 can do the same on top of RepairTemplateStrategy to
    repair before refusing. Built on Mellea 0.9.0's _sample(), the pinned version.
    """

    def __init__(self, *, loop_budget: int = 1) -> None:
        if type(loop_budget) is not int or loop_budget < 1:
            raise ValueError("loop_budget must be a positive integer")
        super().__init__(loop_budget=loop_budget)  # #11 keeps one attempt by default

    async def _sample(self, *args, **kwargs):
        s_result = await super()._sample(*args, **kwargs)
        if not s_result.success:
            s_result.result.parsed_repr = Answer.not_found()  # this is what @generative hands back to answer()
        return s_result


def grounding_args(question: str, passages: list[Passage], m: MelleaSession) -> dict:
    """The requirements / strategy arguments that make answer() reject unsupported answers."""
    return {
        "requirements": [grounding_requirement(question, passages, m.backend)],
        "strategy": RefuseIfUngrounded(),
    }


if __name__ == "__main__":
    session = make_session()
    passages = load_fixture_passages()
    for q in [
        "How many credits is COP 3530?",                 # stated in fixture-cop3530-001 -> answered
        "What are the prerequisites for COP 3530?",      # stated in fixture-cop3530-003 -> answered
        "Who teaches COP 3530?",                         # not in the passages -> "not found in the sources"
        "How many credits is COP 3337?",                 # a different course -> a made-up "3" gets rejected
    ]:
        print(q)
        print("  ", answer(q, passages, session, **grounding_args(q, passages, session)).model_dump_json())
