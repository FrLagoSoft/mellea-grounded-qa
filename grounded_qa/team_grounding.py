"""Record benchmark traces around the unmodified PR #21 pipeline."""

from time import perf_counter

from .answer import answer
from .benchmark_adapters import Pipeline, Response
from .benchmark_run import ResponseError
from .grounding import citation_problem, grounding_requirement
from .repair import RepairOrRefuse
from .schemas import Answer, Passage

REVISION = "d96645dd41ee05a7439e90e8bc53c5415be5333c"
ATTEMPT_BUDGET = 3
REPAIR_POLICY = "PR #21 default: three answer attempts, one judge per valid citation, early model refusal."


class ObservedRepair(RepairOrRefuse):
    async def _sample(self, *args, **kwargs):
        self.result = await super()._sample(*args, **kwargs)
        return self.result


def build(session) -> Pipeline:
    def predict(question: str, passages: tuple[Passage, ...]) -> Response:
        sources = list(passages)
        requirement = grounding_requirement(question, sources, session.backend)
        validate = requirement.validation_fn
        strategy = ObservedRepair(loop_budget=ATTEMPT_BUDGET)
        attempts = []

        async def record_validation(context):
            output = context.last_output()
            candidate = getattr(output, "parsed_repr", None)
            typed = isinstance(candidate, Answer)
            judge_used = typed and candidate.found and citation_problem(candidate, sources) is None
            attempt = {
                "number": len(attempts) + 1,
                "raw": output.value,
                "candidate": candidate.model_dump(mode="json") if typed else None,
                "judge_used": judge_used,
            }
            attempts.append(attempt)
            started = perf_counter()
            try:
                verdict = await validate(context)
            except Exception:
                attempt["validation"] = "judge_error" if judge_used else "validation_error"
                raise
            finally:
                attempt["validation_s"] = round(perf_counter() - started, 6)
            if not typed:
                status = "malformed"
            elif not verdict:
                status = "unsupported" if judge_used else "invalid_citation"
            else:
                status = "supported" if candidate.found else "canonical_refusal"
            attempt.update(validation=status, reason=verdict.reason)
            return verdict

        requirement.validation_fn = record_validation
        try:
            # repair_answer delegates to this same entry point with these two arguments.
            final = answer(question, sources, session, requirements=[requirement], strategy=strategy)
            sampled = strategy.result
            if not sampled.success and (
                len(attempts) != ATTEMPT_BUDGET
                or attempts[-1]["validation"] not in {"invalid_citation", "unsupported"}
            ):
                # Mellea 0.9.0 can hand back partial samples after a later backend failure.
                raise RuntimeError("PR #21 sampling stopped before a supported response or evidence exhaustion")
            outcome = "supported" if final.found else "model_refusal" if sampled.success else "exhausted"
        except Exception as exc:
            if attempts:
                attempts[-1]["outcome"] = "technical_error"
            raise ResponseError(exc, attempts) from exc

        attempts[-1]["outcome"] = outcome
        return Response(final, sampled.result.value, attempts)

    return predict
