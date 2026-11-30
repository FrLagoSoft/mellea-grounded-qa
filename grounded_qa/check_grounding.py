"""Labeled live smoke checks: python -m grounded_qa.check_grounding.

Requires local Ollama with granite4.1:3b. Fixed candidates isolate grounding
from generation randomness. This is not the shared evaluation benchmark.
"""
import asyncio

from mellea import SimpleContext
from mellea.core import ModelOutputThunk

from .answer import make_session
from .fixtures import load_fixture_passages
from .grounding import grounding_requirement
from .schemas import Answer


async def run_checks(backend) -> int:
    passages = load_fixture_passages()
    credits = Answer(text="COP 3530 has 3 credits.", citation_id="fixture-cop3530-001",
                     quote="Number of Credits: 3", found=True)
    prerequisites = Answer(
        text="COP 3337 and either MAD 2104 or COT 3100.",
        citation_id="fixture-cop3530-003",
        quote="Prerequisites Courses: COP 3337 and (MAD 2104 or COT 3100)", found=True,
    )
    cases = [
        ("supported credits", "How many credits is COP 3530?", credits, True),
        ("supported prerequisites", "What are the prerequisites for COP 3530?", prerequisites, True),
        ("unknown citation", "How many credits is COP 3530?",
         credits.model_copy(update={"citation_id": "invented"}), False),
        ("fabricated quote", "How many credits is COP 3530?",
         credits.model_copy(update={"quote": "Number of Credits: 4"}), False),
        ("invented instructor", "Who teaches COP 3530?",
         credits.model_copy(update={"text": "Professor Invented teaches COP 3530."}), False),
        ("contradiction", "How many credits is COP 3530?",
         credits.model_copy(update={"text": "COP 3530 has 4 credits."}), False),
        ("unsupported extra claim", "How many credits is COP 3530?",
         credits.model_copy(update={"text": "COP 3530 has 3 credits and meets every Friday."}), False),
        ("wrong course", "How many credits is COP 3337?",
         credits.model_copy(update={"text": "COP 3337 has 3 credits."}), False),
    ]
    failures = 0
    for name, question, candidate, expected in cases:
        context = SimpleContext().add(ModelOutputThunk(
            candidate.model_dump_json(), parsed_repr=candidate
        ))
        requirement = grounding_requirement(question, passages, backend)
        verdict = await requirement.validate(backend, context)
        passed = bool(verdict) == expected
        failures += not passed
        print(f"{'PASS' if passed else 'FAIL'}: {name}; "
              f"expected={'accept' if expected else 'reject'}, "
              f"actual={'accept' if verdict else 'reject'}", flush=True)
    print(f"{len(cases) - failures}/{len(cases)} live grounding checks passed.")
    return 1 if failures else 0


def main() -> int:
    with make_session() as session:
        return asyncio.run(run_checks(session.backend))


if __name__ == "__main__":
    raise SystemExit(main())
