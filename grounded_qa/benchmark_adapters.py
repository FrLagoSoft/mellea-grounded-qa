"""Adapt the existing model entry points to one benchmark response contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .schemas import Answer, Passage


@dataclass(frozen=True)
class Response:
    """Final response plus the original model output and any available attempt records."""

    answer: str | Answer
    raw_response: str | dict[str, Any]
    attempts: list[dict[str, Any]] = field(default_factory=list)


class Pipeline(Protocol):
    def __call__(self, question: str, passages: tuple[Passage, ...]) -> Response: ...


def baseline(session: Any) -> Pipeline:
    from .baseline import generate

    def predict(question: str, passages: tuple[Passage, ...]) -> Response:
        raw = generate(session, question, passages)
        return Response(answer=raw.strip(), raw_response=raw)

    return predict


def typed_pilot(session: Any) -> Pipeline:
    from .answer import answer_from_passages, format_passages

    def predict(question: str, passages: tuple[Passage, ...]) -> Response:
        candidate = answer_from_passages(
            session,
            question=question,
            passages=format_passages(passages),
            strategy=None,
        )
        # Preserve the candidate even when its found field is false.
        return Response(answer=candidate, raw_response=session.ctx.as_list()[-1].value)

    return predict


def isolated_pipeline(session: Any, factory: Callable[[Any], Pipeline]) -> Pipeline:
    predict = factory(session)

    def isolated(question: str, passages: tuple[Passage, ...]) -> Response:
        try:
            return predict(question, passages)
        finally:
            session.reset()

    return isolated
