"""Issue #10: a typed answer with a citation, built with Mellea's @generative.

Run the demo (needs Ollama running with granite4.1:3b):
    python -m grounded_qa.answer
"""
from __future__ import annotations

from mellea import MelleaSession, generative, start_session

from .fixtures import load_fixture_passages
from .schemas import Answer, Passage

MODEL_ID = "granite4.1:3b"


@generative
def answer_from_passages(question: str, passages: str) -> Answer:
    """Answer the question using only the given passages.

    Each passage starts with its ID in square brackets, like "[some-id] text".

    If one passage answers the question: set found to true, text to a short
    answer, citation_id to that passage's ID (without the brackets), and quote
    to a short phrase copied word for word from that passage.

    If no passage answers the question: set found to false, text to
    "not found in the sources", and citation_id and quote to null.
    """


def format_passages(passages: list[Passage]) -> str:
    """Turn passages into the "[id] text" block the model reads."""
    return "\n\n".join(f"[{p.id}] {p.text}" for p in passages)


def make_session(model_id: str = MODEL_ID) -> MelleaSession:
    """Ollama session at temperature 0, so runs are repeatable."""
    return start_session("ollama", model_id=model_id, model_options={"temperature": 0})


def answer(
    question: str,
    passages: list[Passage] | None = None,
    m: MelleaSession | None = None,
    requirements: list | None = None,
    strategy=None,
) -> Answer:
    """Answer a question from passages and cite the passage used.

    passages: defaults to the hand-made fixtures until retrieval is merged.
    requirements / strategy: passed straight to Mellea, so #11 (grounding
    check) and #12 (retry, then refuse) can plug in without changing this function.
    """
    passages = passages if passages is not None else load_fixture_passages()
    m = m or make_session()
    result = answer_from_passages(
        m,
        question=question,
        passages=format_passages(passages),
        requirements=requirements,
        strategy=strategy,
    )
    m.reset()  # each question is independent; don't carry earlier ones into the next
    if not result.found:
        return Answer.not_found()  # one consistent refusal shape
    return result


if __name__ == "__main__":
    session = make_session()
    for q in [
        "How many credits is COP 3530?",                 # answer in fixture-cop3530-001
        "What are the prerequisites for COP 3530?",      # answer in fixture-cop3530-003
        "Who teaches COP 3530?",                         # not in the passages -> should refuse
    ]:
        print(q)
        print("  ", answer(q, m=session).model_dump_json())