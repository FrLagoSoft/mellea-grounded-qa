"""Shared data shapes for the Grounded Q&A Assistant (issue #10).

Passage is what retrieval hands us; Answer is what every pipeline returns
(the grounded one here, and the plain baseline), so one benchmark script can
score both.
"""
from __future__ import annotations

from pydantic import BaseModel

NOT_FOUND = "not found in the sources"


class Passage(BaseModel):
    id: str    # stable passage ID; this is what Answer.citation_id points to
    doc: str   # source document name
    text: str  # the passage text

    @classmethod
    def from_retriever(cls, hit: dict) -> "Passage":
        """Convert one result of Group 5's retrieve() ({file, chunk_id, text, ...})."""
        return cls(id=f"{hit['file']}-{hit['chunk_id']}", doc=hit["file"], text=hit["text"])


class Answer(BaseModel):
    text: str                       # the answer, or NOT_FOUND
    citation_id: str | None = None  # ID of the passage that supports the answer
    quote: str | None = None        # short phrase copied word for word from that passage
    found: bool                     # False means the passages don't answer the question

    @classmethod
    def not_found(cls) -> "Answer":
        """The standard refusal: no answer, no citation."""
        return cls(text=NOT_FOUND, citation_id=None, quote=None, found=False)