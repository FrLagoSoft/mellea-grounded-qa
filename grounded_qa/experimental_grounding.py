"""Team-approved experimental grounding and repair for Issue #15."""

from __future__ import annotations

import json
from time import perf_counter

from mellea.core import Requirement, ValidationResult
from mellea.stdlib import functional
from mellea.stdlib.context import SimpleContext
from mellea.stdlib.sampling import RepairTemplateStrategy
from pydantic import BaseModel, ValidationError

from .answer import format_passages
from .benchmark_adapters import Pipeline, Response
from .benchmark_run import ResponseError
from .schemas import Answer, Passage

EXPERIMENTAL = True
REVISION = "issue-15-experimental-v4"
REPAIR_POLICY = "One feedback-driven retry. Refuse on evidence exhaustion. Technical failures are errors."
GENERATION = (
    "Answer the question using only the passages below. Use a single passage that "
    "fully supports every material claim and directly answers the question. "
    "Answer briefly. For a supported answer set found=true, cite that passage ID "
    "and copy a nonempty verbatim quote from it, preserving case. If no passage "
    "supports an answer, set found=false, use exactly 'not found in the sources' "
    "as text, and set citation_id and quote to null."
)
EVIDENCE = (
    "Does one exact passage span answer the question on its own? "
    "Find the shortest verbatim span that contains the requested fact or decision. "
    "Return JSON null for span if the passage only discusses a related topic, "
    "or the requested value, rule, time period, or individual outcome is missing. "
    "Never infer decisions or private facts from a general rule."
)
JUDGE = (
    "Check the candidate against the evidence span and passage. "
    "Set answers_question=true only if it gives the requested fact with its conditions. "
    "Set material_claims_supported=true only if every material claim follows explicitly "
    "from the passage. Do not treat terms about different events as interchangeable. "
    "Explain any failure briefly."
)


class EvidenceSpan(BaseModel):
    span: str | None


class SupportVerdict(BaseModel):
    answers_question: bool
    material_claims_supported: bool
    reason: str


async def judge(backend, question: str, answer: Answer, passage: Passage, trace: list[dict]) -> SupportVerdict:
    async def ask(stage: str, prompt: str, data: dict, schema):
        entry = {"stage": stage}
        trace.append(entry)
        output, _ = await functional.ainstruct(
            f"{prompt}\n\nData:\n{json.dumps(data, ensure_ascii=False)}",
            SimpleContext(), backend, strategy=None, format=schema, await_result=True,
        )
        entry["raw"] = output.value
        return schema.model_validate_json(output.value, strict=True)

    data = {"question": question, "passage": passage.text}
    extracted = await ask("evidence_span", EVIDENCE, data, EvidenceSpan)
    span = extracted.span
    if not span or not span.strip() or span not in passage.text:
        return SupportVerdict(
            answers_question=False, material_claims_supported=False,
            reason="The cited passage did not yield a verbatim span answering the question.",
        )
    verdict = await ask(
        "support_verdict", JUDGE,
        {**data, "evidence_span": span, "candidate": answer.text}, SupportVerdict,
    )
    if not verdict.reason.strip():
        raise ValueError("The semantic judge returned no reason")
    return verdict


def build(session) -> Pipeline:
    def predict(question: str, passages: tuple[Passage, ...]) -> Response:
        by_id = {passage.id: passage for passage in passages}
        attempts: list[dict] = []
        generation_started = perf_counter()

        async def validate(ctx) -> ValidationResult:
            nonlocal generation_started
            started = perf_counter()
            output = ctx.last_output()
            raw = output.value if output is not None else None
            attempt = {
                "number": len(attempts) + 1,
                "repair": bool(attempts),
                "raw": raw,
                "generation_interval_s": round(started - generation_started, 6),
                "judge_used": False,
            }
            attempts.append(attempt)

            def finish(status: str, reason: str, passed: bool = False) -> ValidationResult:
                nonlocal generation_started
                generation_started = perf_counter()
                attempt.update(
                    validation=status, reason=reason,
                    validation_s=round(generation_started - started, 6),
                )
                return ValidationResult(passed, reason=reason)

            try:
                answer = Answer.model_validate_json(raw, strict=True)
            except ValidationError:
                return finish("malformed", "Return a valid Answer JSON object with the required fields.")
            attempt["candidate"] = answer.model_dump(mode="json")
            if answer == Answer.not_found():
                return finish("canonical_refusal", "Standard refusal without a citation.", True)
            if not answer.found or not answer.text.strip() or answer.text == Answer.not_found().text:
                return finish("invalid_shape", "For a refusal use the exact phrase and JSON null, not a string, for citation_id and quote. Otherwise set found=true and cite evidence.")
            passage = by_id.get(answer.citation_id)
            if passage is None:
                return finish("unknown_citation", "Use the ID of a supplied passage that supports the answer.")
            if not answer.quote or not answer.quote.strip() or answer.quote not in passage.text:
                return finish("invalid_quote", "Copy an exact nonempty quote from the cited passage, including its case.")
            attempt["judge_used"] = True
            attempt["judge_calls"] = []
            judge_started = perf_counter()
            try:
                verdict = await judge(session.backend, question, answer, passage, attempt["judge_calls"])
            except Exception as exc:
                attempt["judge_s"] = round(perf_counter() - judge_started, 6)
                finish("judge_error", f"{type(exc).__name__}: {exc}")
                raise
            attempt["judge_s"] = round(perf_counter() - judge_started, 6)
            supported = verdict.answers_question and verdict.material_claims_supported
            attempt["judge_verdict"] = verdict.model_dump(mode="json")
            return finish("supported" if supported else "unsupported", verdict.reason, supported)

        try:
            result = session.instruct(
                f"{GENERATION}\n\nQuestion: {question}\n\nPassages:\n{format_passages(passages)}",
                requirements=[Requirement("Check evidence, citation and refusal shape.", validation_fn=validate, check_only=True)],
                strategy=RepairTemplateStrategy(loop_budget=2, concurrency_budget=1),
                format=Answer,
                return_sampling_results=True,
            )
            if result.success:
                raw = result.result.value
                final = Answer.model_validate_json(raw, strict=True)
                outcome = "model_refusal" if not final.found else "supported"
            elif len(attempts) < 2:
                # Mellea can return the first failed sample if the repair call raises.
                raise RuntimeError("Sampling stopped before the repair produced a response")
            elif attempts[-1]["validation"] in ("malformed", "judge_error"):
                raise ValueError(f"Repair ended in a technical failure: {attempts[-1]['reason']}")
            else:
                raw = result.result.value
                final = Answer.not_found()
                outcome = "exhausted"
        except Exception as exc:
            if attempts:
                attempts[-1]["outcome"] = "technical_error"
            raise ResponseError(exc, attempts) from exc

        attempts[-1]["outcome"] = outcome
        return Response(final, raw, attempts)

    return predict
