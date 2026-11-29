#!/usr/bin/env python3
"""Compare graded Issue #15 baseline and experimental runs without inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grounded_qa.benchmark_run import file_digest, read_json, read_run, write_atomic
from scripts.grade_results import load_cells, load_labels, review_rows, summarize_cell

RATE_KEYS = (
    "correct_answer", "hallucination_unanswerable", "correct_refusal", "false_refusal",
    "unsupported_claims_any_question", "valid_citation", "errors",
)


def load_graded(directory: Path, manifest: dict, evidence: dict, dataset: list[dict]) -> tuple[dict, dict]:
    questions = {row["id"]: row for row in dataset}
    cells = load_cells(directory, manifest, evidence)
    review = directory / "review-evaluated.csv"
    labels = load_labels(review, review_rows(cells, questions, evidence))
    summary = read_json(directory / "summary.json")
    if summary["run_id"] != manifest["run_id"] or summary["review_csv_sha256"] != file_digest(review):
        raise ValueError(f"Regenerate the grading summary in {directory}")
    for cell in summary["cells"]:
        key = cell["model"], cell["pipeline"]
        if summarize_cell(cells[key], questions, evidence, labels) != {
            k: v for k, v in cell.items() if k not in ("model", "pipeline")
        }:
            raise ValueError(f"Summary and raw labels differ in {directory} for {key}")
    return cells, {(row["model"], row["pipeline"]): row for row in summary["cells"]}


def latency(records: list[dict]) -> dict:
    elapsed = [row["latency_s"] for row in records]
    return {"mean_s": mean(elapsed), "median_s": median(elapsed)}


def repair_metrics(records: list[dict]) -> dict:
    traces = [row.get("attempts", []) for row in records]
    accepted = {"supported", "canonical_refusal"}
    repaired = [attempts for attempts in traces if len(attempts) > 1]
    started_repairs = [
        attempts for attempts in traces
        if len(attempts) > 1 or (
            len(attempts) == 1
            and attempts[0]["validation"] not in accepted | {"judge_error"}
            and attempts[0].get("outcome") == "technical_error"
        )
    ]
    successes = [attempts[-1] for attempts in repaired if attempts[-1].get("outcome") in ("supported", "model_refusal")]
    attempts = [attempt for trace in traces for attempt in trace]
    completed = [attempt for attempt in attempts if attempt["validation"] != "judge_error"]
    return {
        "completed_validations": len(completed),
        "rejected_validations": sum(attempt["validation"] not in accepted for attempt in completed),
        "responses": len(records),
        "initial_rejections": sum(
            bool(trace) and trace[0]["validation"] not in accepted | {"judge_error"} for trace in traces
        ),
        "repairs_attempted": len(started_repairs),
        "repairs_with_accepted_output": len(successes),
        "repair_success_rate": len(successes) / len(started_repairs) if started_repairs else None,
        "repairs_to_supported_answer": sum(attempt["outcome"] == "supported" for attempt in successes),
        "repairs_to_model_refusal": sum(attempt["outcome"] == "model_refusal" for attempt in successes),
        "exhaustion_refusals": sum(bool(trace) and trace[-1].get("outcome") == "exhausted" for trace in traces),
        "recorded_generations": len(attempts),
        "judge_calls": sum(len(attempt.get("judge_calls", [])) for attempt in attempts),
        "mean_judge_s_per_response": sum(attempt.get("judge_s", 0.0) for attempt in attempts) / len(records),
    }


def compare(baseline: Path, experiment: Path) -> dict:
    bm, be, bq = read_run(baseline)
    gm, ge, gq = read_run(experiment)
    if (
        bm["source"] != "live-ollama" or gm["source"] != "live-ollama"
        or bm["split"] != "full" or gm["split"] != "full"
        or bm["arms"] != ["baseline"] or gm["arms"] != ["experimental-grounded"]
        or not gm["provenance"]["grounded_adapter"]["experimental"]
        or gm["provenance"]["baseline_run_id"] != bm["run_id"]
        or gm["provenance"]["baseline_retrieval_sha256"] != bm["retrieval_sha256"]
        or bq != gq or be != ge
    ):
        raise ValueError("The inputs are not a matched full baseline and experimental run")
    for key in ("backend", "python", "packages", "context_type", "request_timeout_s"):
        if bm["provenance"][key] != gm["provenance"][key]:
            raise ValueError(f"Incompatible provenance: {key}")
    for key in ("options", "top_k", "models", "majority_voting"):
        if bm[key] != gm[key]:
            raise ValueError(f"Incompatible run setting: {key}")

    bc, bs = load_graded(baseline, bm, be, bq)
    gc, gs = load_graded(experiment, gm, ge, gq)
    models = {}
    for model in bm["models"]:
        old = bs[model, "baseline"]
        new = gs[model, "experimental-grounded"]
        baseline_time = latency(bc[model, "baseline"])
        experiment_time = latency(gc[model, "experimental-grounded"])
        models[model] = {
            "baseline": {**old, "latency": baseline_time},
            "experimental": {**new, "latency": experiment_time},
            "delta_percentage_points": {
                key: 100 * (new[key]["rate"] - old[key]["rate"])
                if old[key]["rate"] is not None and new[key]["rate"] is not None else None
                for key in RATE_KEYS
            },
            "latency_delta_s": {key: experiment_time[key] - baseline_time[key] for key in baseline_time},
            "repair": repair_metrics(gc[model, "experimental-grounded"]),
        }
    return {
        "preliminary": True,
        "baseline_run_id": bm["run_id"],
        "experimental_run_id": gm["run_id"],
        "shared_retrieval_sha256": bm["retrieval_sha256"],
        "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    try:
        summary = compare(args.baseline, args.experiment)
        output = args.experiment / "comparison.json"
        write_atomic(output, json.dumps(summary, indent=2) + "\n")
        print(output)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Comparison stopped: {exc}\n")


if __name__ == "__main__":
    main()
