"""Freeze evaluation inputs and persist benchmark runs safely."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from .benchmark_adapters import Pipeline
from .benchmark_config import MODELS, OPTIONS, PILOT_IDS, TOP_K
from .retrieval import BM25Retriever, ROOT
from .schemas import Answer, Passage

ARTIFACT_VERSION = 1
TEMP_PREFIX = "._benchmark-write-"


class ResponseError(Exception):
    """Technical adapter failure carrying the trace recorded before it failed."""

    def __init__(self, cause: Exception, attempts: list[dict]):
        super().__init__(str(cause))
        self.cause = cause
        self.attempts = attempts


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_atomic(path: Path, content: str) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, prefix=TEMP_PREFIX, delete=False
        ) as stream:
            temp_path = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temp_path.replace(path)
        if os.name != "nt":  # Windows can't open a directory to fsync it
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@contextmanager
def locked_run(directory: Path) -> Iterator[None]:
    with (directory / ".lock").open("a", encoding="utf-8") as lock:
        try:
            if os.name == "nt":  # fcntl is POSIX-only; lock the first byte on Windows
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as exc:
            raise ValueError(f"Run is in use: {directory}") from exc
        yield


def evaluation(split: str) -> list[dict]:
    if split not in ("pilot", "full"):
        raise ValueError(f"Unknown evaluation split: {split}")
    answerable = read_json(ROOT / "benchmark/answerable.json")
    unanswerable = read_json(ROOT / "benchmark/unanswerable.json")
    for rows, prefix, count, is_answerable in (
        (answerable, "A", 45, True), (unanswerable, "U", 15, False)
    ):
        if [row["id"] for row in rows] != [f"{prefix}{i:03}" for i in range(1, count + 1)]:
            raise ValueError(f"Expected all {count} {prefix} question IDs in order")
        if any(row["answerable"] is not is_answerable for row in rows):
            raise ValueError(f"Incorrect answerability flags in split {prefix}")
    rows = answerable + unanswerable
    return [row for row in rows if row["id"] in PILOT_IDS] if split == "pilot" else rows


def freeze_evidence(questions: list[dict]) -> dict:
    retriever = BM25Retriever()
    passage_ids = {
        id(chunk): f"{Path(chunk.doc).stem}-{index:03}"
        for index, chunk in enumerate(retriever.chunks, 1)
    }
    return {
        question["id"]: [
            {"id": passage_ids[id(chunk)], "doc": chunk.doc, "text": chunk.text, "score": score}
            for chunk, score in retriever.search(question["question"], k=TOP_K)
        ]
        for question in questions
    }


def raw_path(directory: Path, model: str, arm: str) -> Path:
    return directory / f"{model.replace(':', '-')}_{arm}.jsonl"


def read_records(path: Path, manifest: dict, model: str, arm: str, evidence: dict) -> list[dict]:
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    ids = [record["question_id"] for record in records]
    if ids != manifest["question_ids"][: len(ids)]:
        raise ValueError(f"Unexpected, duplicate, or out-of-order question IDs in {path}")
    for record in records:
        expected_passages = [p["id"] for p in evidence[record["question_id"]]]
        if (
            record["run_id"] != manifest["run_id"]
            or record["model"] != model
            or record["pipeline"] != arm
            or record["passage_ids"] != expected_passages
            or record["status"] not in ("ok", "error")
        ):
            raise ValueError(f"Record does not match its run or evidence in {path}")
    return records


def read_run(directory: Path) -> tuple[dict, dict, list[dict]]:
    manifest = read_json(directory / "manifest.json")
    fields = {key: value for key, value in manifest.items() if key != "run_id"}
    if manifest["version"] != ARTIFACT_VERSION or manifest["run_id"] != digest(fields):
        raise ValueError("Invalid run manifest")
    allowed_arms = (
        (["baseline"], ["baseline", "grounded"], ["grounded"], ["experimental-grounded"])
        if manifest["split"] == "full"
        else (["baseline", "grounded"], ["baseline", "typed-pilot"], ["grounded"], ["experimental-grounded"])
    )
    if manifest["models"] != list(MODELS) or manifest["arms"] not in allowed_arms:
        raise ValueError("Unexpected model or pipeline for this evaluation split")
    evidence = read_json(directory / "retrieval.json")
    questions = evaluation(manifest["split"])
    if (
        manifest["dataset_sha256"] != digest(questions)
        or manifest["question_ids"] != [q["id"] for q in questions]
        or manifest["retrieval_sha256"] != digest(evidence)
        or set(evidence) != set(manifest["question_ids"])
    ):
        raise ValueError("Run manifest does not match the dataset or retrieval snapshot")
    return manifest, evidence, questions


def run(
    directory: Path,
    *,
    split: str,
    source: str,
    provenance: dict,
    arms: tuple[str, ...],
    make_pipeline: Callable[[str, str], Pipeline],
    frozen_evidence: dict | None = None,
) -> None:
    questions = evaluation(split)
    evidence = freeze_evidence(questions) if frozen_evidence is None else {
        question["id"]: frozen_evidence[question["id"]] for question in questions
    }
    manifest = {
        "version": ARTIFACT_VERSION,
        "split": split,
        "source": source,
        "models": list(MODELS),
        "arms": list(arms),
        "options": OPTIONS,
        "top_k": TOP_K,
        "majority_voting": False,
        "provenance": provenance,
        "dataset_sha256": digest(questions),
        "retrieval_sha256": digest(evidence),
        "question_ids": [question["id"] for question in questions],
    }
    manifest["run_id"] = digest(manifest)

    directory.mkdir(parents=True, exist_ok=True)
    with locked_run(directory):
        manifest_path = directory / "manifest.json"
        evidence_path = directory / "retrieval.json"
        if manifest_path.exists():
            previous, _, _ = read_run(directory)
            if previous != manifest:
                raise ValueError("Run settings or provenance changed. Use a new output directory.")
        else:
            if any(
                path.name not in (".lock", "retrieval.json") and not path.name.startswith(TEMP_PREFIX)
                for path in directory.iterdir()
            ):
                raise ValueError("Output directory contains files without a run manifest")
            write_atomic(evidence_path, json_text(evidence) + "\n")
            write_atomic(manifest_path, json_text(manifest) + "\n")

        for model in MODELS:
            for arm in arms:
                path = raw_path(directory, model, arm)
                records = read_records(path, manifest, model, arm, evidence)
                if len(records) == len(questions):
                    continue
                pipeline = make_pipeline(model, arm)
                for question in questions[len(records):]:
                    hits = evidence[question["id"]]
                    record = invoke(pipeline, manifest["run_id"], model, arm, question, hits)
                    records.append(record)
                    # At most 60 short rows per cell. Replace the whole file to avoid torn rows.
                    write_atomic(path, "".join(json_text(row) + "\n" for row in records))
                    print(f"{model} {arm} {record['question_id']} {record['status']}", flush=True)


def invoke(
    pipeline: Pipeline, run_id: str, model: str, arm: str, question: dict, hits: list[dict]
) -> dict:
    record = {
        "run_id": run_id,
        "model": model,
        "pipeline": arm,
        "question_id": question["id"],
        "passage_ids": [p["id"] for p in hits],
    }
    start = time.perf_counter()
    try:
        response = pipeline(question["question"], tuple(Passage(**hit) for hit in hits))
        raw = {"raw_response": response.raw_response, "attempts": response.attempts}
        json_text(raw)  # Check the adapter output before writing it to disk.
        record.update(raw)
        answer = response.answer
        if arm != "baseline" and not isinstance(answer, Answer):
            raise TypeError("The Mellea adapter must return a typed Answer")
        text = answer.text if isinstance(answer, Answer) else answer
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty or invalid final response")
        record.update(status="ok", answer=answer.model_dump() if isinstance(answer, Answer) else text)
    except ResponseError as exc:
        record.update(
            status="error", attempts=exc.attempts,
            error={"type": type(exc.cause).__name__, "message": str(exc.cause)},
        )
    except Exception as exc:
        record.update(status="error", error={"type": type(exc).__name__, "message": str(exc)})
    return {**record, "latency_s": round(time.perf_counter() - start, 6)}
