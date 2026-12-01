#!/usr/bin/env python3
"""Compare graded Issue #15 runs without inference."""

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


def match(baseline: tuple, guarded: tuple, arm: str) -> None:
    bm, be, bq = baseline
    gm, ge, gq = guarded
    adapter = gm["provenance"]["grounded_adapter"] or {}
    if (
        bm["source"] != "live-ollama" or gm["source"] != "live-ollama"
        or bm["split"] != "full" or gm["split"] != "full"
        or bm["arms"] != ["baseline"] or gm["arms"] != [arm]
        or adapter.get("experimental") != (arm == "experimental-grounded")
        or gm["provenance"]["baseline_run_id"] != bm["run_id"]
        or gm["provenance"]["baseline_retrieval_sha256"] != bm["retrieval_sha256"]
        or bq != gq or be != ge
    ):
        raise ValueError(f"The full baseline and {arm} run are not matched")
    for key in ("backend", "python", "packages", "context_type", "request_timeout_s"):
        if bm["provenance"][key] != gm["provenance"][key]:
            raise ValueError(f"Incompatible provenance: {key}")
    for key in ("options", "top_k", "models", "majority_voting"):
        if bm[key] != gm[key]:
            raise ValueError(f"Incompatible run setting: {key}")


def rate_delta(before: dict, after: dict) -> dict:
    return {
        key: 100 * (after[key]["rate"] - before[key]["rate"])
        if before[key]["rate"] is not None and after[key]["rate"] is not None else None
        for key in RATE_KEYS
    }


def compare(baseline: Path, experiment: Path) -> dict:
    base_run, experiment_run = read_run(baseline), read_run(experiment)
    match(base_run, experiment_run, "experimental-grounded")
    bm, be, bq = base_run
    gm, ge, gq = experiment_run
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
            "delta_percentage_points": rate_delta(old, new),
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


def compare_team(baseline: Path, experiment: Path, team: Path) -> dict:
    comparison = compare(baseline, experiment)
    team_run = read_run(team)
    match(read_run(baseline), team_run, "grounded")
    gm, ge, gq = team_run
    adapter = gm["provenance"]["grounded_adapter"]
    if adapter["entry_point"] != "grounded_qa.team_grounding:build":
        raise ValueError("The team run must use the PR #21 benchmark adapter")
    cells, grades = load_graded(team, gm, ge, gq)
    comparison.update(team_run_id=gm["run_id"], team_revision=adapter["revision"])
    for model, stats in comparison["models"].items():
        records = cells[model, "grounded"]
        stats["team"] = {**grades[model, "grounded"], "latency": latency(records)}
        for arm in ("baseline", "experimental"):
            stats[f"team_vs_{arm}_percentage_points"] = rate_delta(stats[arm], stats["team"])
            stats[f"team_vs_{arm}_latency_s"] = {
                key: value - stats[arm]["latency"][key] for key, value in stats["team"]["latency"].items()
            }
        stats["team_repair"] = repair_metrics(records)
        del stats["team_repair"]["mean_judge_s_per_response"]  # PR #21 records whole validation time.
        stats["team_repair"]["judge_calls"] = sum(
            attempt["judge_used"] for record in records for attempt in record.get("attempts", ())
        )
        stats["team_repair"]["retry_generations"] = sum(
            max(0, len(record.get("attempts", ())) - 1) for record in records
        )
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--team", type=Path, help="add the graded PR #21 run to the comparison")
    args = parser.parse_args()
    try:
        if args.team is None:
            summary = compare(args.baseline, args.experiment)
        else:
            summary = compare_team(args.baseline, args.experiment, args.team)
        output = (args.team or args.experiment) / "comparison.json"
        write_atomic(output, json.dumps(summary, indent=2) + "\n")
        print(output)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Comparison stopped: {exc}\n")


if __name__ == "__main__":
    main()
