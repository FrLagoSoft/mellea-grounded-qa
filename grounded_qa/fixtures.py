"""Hand-made sample passages, so we can build before retrieval (Group 5) is merged."""
from __future__ import annotations

import json
from pathlib import Path

from .schemas import Passage

FIXTURE_FILE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "passages.jsonl"


def load_fixture_passages(path: Path = FIXTURE_FILE) -> list[Passage]:
    """Read one Passage per line from a .jsonl file."""
    with open(path, encoding="utf-8") as f:
        return [Passage.model_validate_json(line) for line in f if line.strip()]