"""Live fixture acceptance checks: python -m grounded_qa.check_repair --repeat 2.

Unlike the demo, returns nonzero on false refusals or invented answers.
This small fixture set does not replace Group 6's shared evaluation set.
"""
import argparse
import re

from .answer import make_session
from .fixtures import load_fixture_passages
from .grounding import citation_problem
from .repair import repair_answer
from .schemas import Answer, Passage


# Expected facts are used only for scoring, never passed to the answering model.
CASES = [
    ("How many credits is COP 3530?", "fixture-cop3530-001", ("3",)),
    ("What are the prerequisites for COP 3530?", "fixture-cop3530-003",
     ("COP 3337", "MAD 2104", "COT 3100")),
    ("Who teaches COP 3530?", None, ()),
    ("How many credits is COP 3337?", None, ()),
]


def acceptance_problem(
    result: Answer, passages: list[Passage], expected_id: str | None, facts: tuple[str, ...]
) -> str | None:
    if expected_id is None:
        return None if result == Answer.not_found() else "Expected the standard refusal."
    if not result.found:
        return "False refusal: this question is answerable from the fixtures."
    if result.citation_id != expected_id:
        return "Unexpected citation for the expected fixture answer."
    problem = citation_problem(result, passages)
    if problem:
        return problem
    for fact in facts:
        pattern = r"(?<!\w)" + r"\s*".join(re.escape(part) for part in fact.split()) + r"(?!\w)"
        if not re.search(pattern, result.text, re.IGNORECASE):
            return f"Expected answer fact missing: {fact}"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1, help="Number of complete fixture runs")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    passages = load_fixture_passages()
    failures = 0
    for iteration in range(1, args.repeat + 1):
        with make_session() as session:
            for question, expected_id, facts in CASES:
                result = repair_answer(question, passages, session)
                problem = acceptance_problem(result, passages, expected_id, facts)
                failures += problem is not None
                print(f"{'FAIL' if problem else 'PASS'} [{iteration}]: {question}", flush=True)
                print(result.model_dump_json(), flush=True)
                if problem:
                    print(problem, flush=True)
    total = len(CASES) * args.repeat
    print(f"{total - failures}/{total} live repair checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
