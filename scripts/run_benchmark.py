#!/usr/bin/env python3
"""Run the two Granite sizes on the same frozen FIU policy passages."""

from __future__ import annotations

import argparse
from importlib import import_module, metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grounded_qa.benchmark_adapters import baseline, isolated_pipeline, typed_pilot
from grounded_qa.benchmark_config import MODELS, OLLAMA_URL, OPTIONS, REQUEST_TIMEOUT_SECONDS, TOP_K
from grounded_qa.benchmark_run import file_digest, raw_path, read_records, read_run, run

TEAM_ADAPTER = "grounded_qa.team_grounding:build"
MEASURED_SCHEMA = "cf2a9b574d038d7b2830a943ea19bf9f5aa5711b40d2af8e35a5ca4a4a098460"
TEAM_SCHEMA = "78b3ee4f6afaa0dc5bc3d4676391962047e590b2c5ec5d08d50d35df2b068b3f"


def load_grounded_factory(spec: str):
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("Use --grounded-adapter package.module:factory")
    module = import_module(module_name)
    factory = getattr(module, attribute, None)
    revision = getattr(module, "REVISION", None)
    repair_policy = getattr(module, "REPAIR_POLICY", None)
    if not callable(factory) or not all(isinstance(v, str) and v.strip() for v in (revision, repair_policy)):
        raise ValueError("The grounded adapter must export a factory, REVISION, and REPAIR_POLICY")
    return factory, {
        "entry_point": spec,
        "experimental": getattr(module, "EXPERIMENTAL", False) is True,
        "revision": revision,
        "repair_policy": repair_policy,
        "source_sha256": file_digest(Path(module.__file__)),
    }


def ollama_inventory() -> dict:
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(OLLAMA_URL + "/api/version", timeout=5) as response:
            version = json.load(response)["version"]
        with opener.open(OLLAMA_URL + "/api/tags", timeout=5) as response:
            installed = {model["name"]: model for model in json.load(response)["models"]}
    except (URLError, TimeoutError) as exc:
        raise ValueError(f"Cannot reach Ollama at {OLLAMA_URL}. Start the server as shown in README.md.") from exc
    inventory = {}
    for tag in MODELS:
        model = installed.get(tag)
        if model is None or not model.get("digest"):
            raise ValueError(f"Missing local model. Run: ollama pull {tag}")
        quantization = model.get("details", {}).get("quantization_level", "")
        if quantization.upper() != "Q4_K_M":
            raise ValueError(f"{tag} must be Q4_K_M. Ollama reports {quantization!r}.")
        inventory[tag] = {"digest": model["digest"], "quantization": quantization}
    return {"url": OLLAMA_URL, "version": version, "models": inventory}


def make_session(model: str):
    from mellea import start_session
    from mellea.backends import ModelOption

    return start_session(
        "ollama",
        model_id=model,
        context_type="simple",
        base_url=OLLAMA_URL,
        timeout=REQUEST_TIMEOUT_SECONDS,
        model_options={
            ModelOption.TEMPERATURE: OPTIONS["temperature"],
            ModelOption.SEED: OPTIONS["seed"],
            ModelOption.CONTEXT_WINDOW: OPTIONS["num_ctx"],
            ModelOption.MAX_NEW_TOKENS: OPTIONS["num_predict"],
        },
    )


def provenance(backend: dict, adapter: dict | None) -> dict:
    paths = (
        "grounded_qa/answer.py",
        "grounded_qa/baseline.py",
        "grounded_qa/benchmark_adapters.py",
        "grounded_qa/benchmark_config.py",
        "grounded_qa/benchmark_run.py",
        "grounded_qa/retrieval.py",
        "grounded_qa/schemas.py",
        "scripts/run_benchmark.py",
        "requirements.txt",
    )
    if adapter and adapter.get("entry_point") == TEAM_ADAPTER:
        paths += ("grounded_qa/grounding.py", "grounded_qa/repair.py")
    return {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {path: file_digest(ROOT / path) for path in paths},
        "python": platform.python_version(),
        "packages": dict(sorted((dist.metadata["Name"], dist.version) for dist in metadata.distributions())),
        "backend": backend,
        "grounded_adapter": adapter,
        "request_timeout_s": REQUEST_TIMEOUT_SECONDS,
        "context_type": "simple",
    }


def reuse_baseline(directory: Path, current: dict) -> dict:
    manifest, evidence, questions = read_run(directory)
    if (
        manifest["source"] != "live-ollama" or manifest["split"] != "full"
        or manifest["arms"] != ["baseline"] or manifest["options"] != OPTIONS
        or manifest["top_k"] != TOP_K or manifest["majority_voting"]
    ):
        raise ValueError("Saved baseline must be a compatible full live baseline-only run")
    saved = manifest["provenance"]
    for key in ("backend", "packages", "python", "context_type", "request_timeout_s"):
        if saved[key] != current[key]:
            raise ValueError(f"Saved baseline provenance differs for {key}")
    for path in ("baseline", "benchmark_config", "benchmark_adapters", "retrieval", "schemas"):
        file = f"grounded_qa/{path}.py"
        pair = (saved["source_sha256"][file], current["source_sha256"][file])
        if (
            path == "schemas" and (current.get("grounded_adapter") or {}).get("entry_point") == TEAM_ADAPTER
            and pair == (MEASURED_SCHEMA, TEAM_SCHEMA)
        ):
            # PR #21 makes Answer fields required and nullable. Passage and plain text are unchanged.
            continue
        if pair[0] != pair[1]:
            raise ValueError(f"Saved baseline provenance differs for {file}")
    for model in MODELS:
        records = read_records(raw_path(directory, model, "baseline"), manifest, model, "baseline", evidence)
        if len(records) != len(questions) or any(row["status"] != "ok" for row in records):
            raise ValueError(f"Saved baseline is incomplete or has errors for {model}")
    current["baseline_run_id"] = manifest["run_id"]
    current["baseline_retrieval_sha256"] = manifest["retrieval_sha256"]
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="run two answerable and two unanswerable cases per cell")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--grounded-adapter", metavar="MODULE:FACTORY", help="local #11/#12 integration adapter")
    mode.add_argument("--baseline-only", action="store_true", help="run all 60 plain-RAG questions per model")
    parser.add_argument("--out-dir", type=Path, help="run directory, reused only with identical inputs")
    parser.add_argument("--reuse-baseline", type=Path, help="run only the guarded arm using a saved full baseline")
    args = parser.parse_args()
    if args.reuse_baseline and not args.grounded_adapter:
        parser.error("--reuse-baseline requires --grounded-adapter")

    if args.pilot and args.baseline_only:
        parser.error("--baseline-only runs the full question set and cannot be used with --pilot")
    if not (args.pilot or args.grounded_adapter or args.baseline_only):
        parser.error("the full comparison requires --grounded-adapter MODULE:FACTORY for #11/#12; use --pilot or --baseline-only")

    try:
        factories = {"baseline": baseline}
        adapter = None
        if args.grounded_adapter:
            factory, adapter = load_grounded_factory(args.grounded_adapter)
            if adapter["experimental"] and not args.reuse_baseline:
                parser.error("the experimental adapter requires --reuse-baseline")
            if args.reuse_baseline:
                factories.clear()
            factories["experimental-grounded" if adapter["experimental"] else "grounded"] = factory
        elif args.pilot:
            factories["typed-pilot"] = typed_pilot
            adapter = {"entry_point": "grounded_qa.benchmark_adapters:typed_pilot", "repair_policy": "none"}
        backend = ollama_inventory()

        def pipeline(model: str, name: str):
            if ollama_inventory() != backend:
                raise ValueError("Ollama version or local model digest changed during the run")
            return isolated_pipeline(make_session(model), factories[name])

        split = "pilot" if args.pilot else "full"
        current = provenance(backend, adapter)
        evidence = reuse_baseline(args.reuse_baseline, current) if args.reuse_baseline else None
        if args.reuse_baseline and args.out_dir is None:
            parser.error("--reuse-baseline requires a distinct --out-dir")
        run(
            args.out_dir or ROOT / "results" / "issue-15" / ("baseline" if args.baseline_only else split),
            split=split,
            source="live-ollama",
            provenance=current,
            frozen_evidence=evidence,
            arms=tuple(factories),
            make_pipeline=pipeline,
        )
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Repeat the command to resume completed cells.\n")
    except (OSError, ValueError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Benchmark stopped: {exc}\n")


if __name__ == "__main__":
    main()
