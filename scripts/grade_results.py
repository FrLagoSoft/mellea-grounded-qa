#!/usr/bin/env python3
"""Prepare blind review rows and aggregate human labels without model calls."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grounded_qa.benchmark_run import (
    digest, file_digest, locked_run, raw_path, read_records, read_run, write_atomic,
)

LABELS = ("correct", "clean_refusal", "unsupported_claims", "citation_valid", "review_note")
REVIEW_FIELDS = (
    "review_id", "question_id", "question", "answerable", "expected_answer",
    "reference_source", "reference_passage", "retrieved_passages", "response",
    "citation_id", "quote",
)


def load_cells(directory: Path, manifest: dict, evidence: dict) -> dict:
    cells = {}
    for model in manifest["models"]:
        for arm in manifest["arms"]:
            records = read_records(raw_path(directory, model, arm), manifest, model, arm, evidence)
            if len(records) != len(manifest["question_ids"]):
                raise ValueError(f"Finish recording all questions before grading {model} / {arm}")
            cells[model, arm] = records
    return cells


def review_id(record: dict) -> str:
    return digest(record)


def review_rows(cells: dict, questions: dict, evidence: dict) -> list[dict]:
    rows = []
    for records in cells.values():
        for record in records:
            if record["status"] == "error":
                continue
            qid = record["question_id"]
            question = questions[qid]
            answer = record["answer"]
            typed = answer if isinstance(answer, dict) else {}
            rows.append({
                "review_id": review_id(record),
                "question_id": qid,
                "question": question["question"],
                "answerable": str(question["answerable"]).lower(),
                "expected_answer": question["expected_answer"],
                "reference_source": question["source_document"] or "",
                "reference_passage": question["supporting_passage"] or "",
                "retrieved_passages": "\n".join(f"[{p['id']}] {p['doc']} | {p['text']}" for p in evidence[qid]),
                "response": typed["text"] if typed else answer,
                "citation_id": typed.get("citation_id") or "",
                "quote": typed.get("quote") or "",
            })
    return sorted(rows, key=lambda row: row["review_id"])


def export_review(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise ValueError(f"Review file already exists: {path}")
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS + LABELS)
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(path, stream.getvalue())


def load_labels(path: Path, rows: list[dict]) -> dict:
    expected = {row["review_id"]: row for row in rows}
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(REVIEW_FIELDS + LABELS):
            raise ValueError("Review CSV headers have changed")
        for row in reader:
            key = row["review_id"]
            if None in row or key in labels or key not in expected:
                raise ValueError(f"Unexpected or duplicate review ID: {key}")
            if any(row[field] != expected[key][field] for field in REVIEW_FIELDS):
                raise ValueError(f"Review evidence columns changed for {key}")
            labels[key] = parse_label(row)

    if set(labels) != set(expected):
        raise ValueError(f"Missing {len(expected) - len(labels)} review rows")
    return labels


def parse_label(row: dict) -> dict:
    flags = ("correct", "clean_refusal", "citation_valid")
    if any(row[field] not in ("0", "1") for field in flags):
        raise ValueError(f"Set correct, clean_refusal, and citation_valid to 0 or 1 for {row['review_id']}")
    label = {field: row[field] == "1" for field in flags}
    claims = row["unsupported_claims"]
    if claims is None or row["review_note"] is None:
        raise ValueError(f"Incomplete review row: {row['review_id']}")
    label["unsupported_claims"] = claims.strip()
    answerable = row["answerable"] == "true"
    if label["correct"] and (not answerable or label["clean_refusal"] or label["unsupported_claims"]):
        raise ValueError(f"Contradictory correct-answer label for {row['review_id']}")
    if label["clean_refusal"] and (label["unsupported_claims"] or label["citation_valid"]):
        raise ValueError(f"Contradictory clean-refusal label for {row['review_id']}")
    if not answerable and not label["clean_refusal"] and not label["unsupported_claims"] and not row["review_note"].strip():
        raise ValueError(f"Explain the unanswerable response if it is neither a clean refusal nor an unsupported answer: {row['review_id']}")
    return label


def ratio(numerator: int, denominator: int) -> dict:
    return {"n": numerator, "of": denominator, "rate": numerator / denominator if denominator else None}


def summarize_cell(records: list[dict], questions: dict, evidence: dict, labels: dict) -> dict:
    answerable_count = sum(questions[row["question_id"]]["answerable"] for row in records)
    unanswerable_count = len(records) - answerable_count
    errors = [row for row in records if row["status"] == "error"]
    scored = [(row, labels[review_id(row)]) for row in records if row["status"] == "ok"]

    for row, label in scored:
        answer = row["answer"]
        if label["citation_valid"] and isinstance(answer, dict):
            citation = next((p for p in evidence[row["question_id"]] if p["id"] == answer["citation_id"]), None)
            quote = answer["quote"]
            if citation is None or not quote or not quote.strip() or quote not in citation["text"]:
                raise ValueError(f"Valid typed citation must identify a retrieved passage and an exact quote: {row['question_id']}")

    ans = [label for row, label in scored if questions[row["question_id"]]["answerable"]]
    una = [label for row, label in scored if not questions[row["question_id"]]["answerable"]]
    substantive = [label for _, label in scored if not label["clean_refusal"]]
    return {
        "correct_answer": ratio(sum(label["correct"] for label in ans), answerable_count),
        "hallucination_unanswerable": ratio(sum(bool(label["unsupported_claims"]) for label in una), unanswerable_count),
        "correct_refusal": ratio(sum(label["clean_refusal"] for label in una), unanswerable_count),
        "false_refusal": ratio(sum(label["clean_refusal"] for label in ans), answerable_count),
        "unsupported_claims_any_question": ratio(sum(bool(label["unsupported_claims"]) for _, label in scored), len(records)),
        "valid_citation": ratio(sum(label["citation_valid"] for label in substantive), len(substantive)),
        "errors": ratio(len(errors), len(records)),
        "error_question_ids": [row["question_id"] for row in errors],
        "graded_responses": len(scored),
    }


def grade(directory: Path, review_path: Path, prepare: bool) -> None:
    with locked_run(directory):
        manifest, evidence, dataset = read_run(directory)
        questions = {row["id"]: row for row in dataset}
        cells = load_cells(directory, manifest, evidence)
        rows = review_rows(cells, questions, evidence)
        if prepare:
            export_review(review_path, rows)
            print(f"Wrote {len(rows)} review rows to {review_path}")
            return

        labels = load_labels(review_path, rows)
        summaries = [
            {"model": model, "pipeline": arm, **summarize_cell(records, questions, evidence, labels)}
            for (model, arm), records in cells.items()
        ]
        summary = {
            "run_id": manifest["run_id"],
            "source": manifest["source"],
            "split": manifest["split"],
            "review_csv_sha256": file_digest(review_path),
            "complete_live_comparison": (
                manifest["source"] == "live-ollama"
                and manifest["split"] == "full"
                and manifest["arms"] == ["baseline", "grounded"]
                and all(cell["errors"]["n"] == 0 for cell in summaries)
            ),
            "cells": summaries,
        }
        write_atomic(directory / "summary.json", json.dumps(summary, indent=2) + "\n")
        print(f"Wrote {directory / 'summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--prepare-review", action="store_true", help="write an ungraded, blinded review CSV")
    parser.add_argument("--review", type=Path, help="path to review CSV (default: RUN_DIR/review.csv)")
    args = parser.parse_args()
    try:
        grade(args.run_dir, args.review or args.run_dir / "review.csv", args.prepare_review)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"Grading stopped: {exc}\n")


if __name__ == "__main__":
    main()
