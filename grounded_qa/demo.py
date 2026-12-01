"""Issue #8 demo: plain RAG vs. the Mellea guardrail on the same question.

From a clean clone (only `pip install -r requirements.txt` needed):

    python -m grounded_qa.demo                       # replay the archived Issue #15 run, no model needed
    python -m grounded_qa.demo --model granite3.3:2b
    python -m grounded_qa.demo --questions A001 U003

With Ollama running and the model pulled (`ollama pull granite3.3:8b`):

    python -m grounded_qa.demo --live                # ask the model again, right now

Default questions:
  A001  answerable: the guardrail answers and cites an exact quote.
  U012  unanswerable: plain RAG on 8B told a student FIU "could accept up to
        90 credits" from an unreviewed university; the guardrail refuses.
  U015  unanswerable: the guardrail's first attempt invented an appeal
        timeline, the grounding check rejected it, and the repair loop
        turned it into a refusal.
"""
import argparse
import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results" / "issue-15"
BENCHMARK = ROOT / "benchmark"
DEFAULT_QUESTIONS = ("A001", "U012", "U015")
ARMS = {  # label -> (archive dir, file suffix)
    "plain RAG": ("baseline", "baseline"),
    "Mellea guardrail": ("team-grounded", "grounded"),
}


def wrap(text, indent="      "):
    return textwrap.fill(" ".join(str(text).split()), width=100, initial_indent=indent, subsequent_indent=indent)


def load_questions():
    questions = {}
    for name in ("answerable.json", "unanswerable.json"):
        for q in json.loads((BENCHMARK / name).read_text(encoding="utf-8")):
            questions[q["id"]] = q
    return questions


def archived(model):
    """{(arm label, question id): record} from the saved Issue #15 run."""
    tag = model.replace(":", "-")
    records = {}
    for label, (directory, suffix) in ARMS.items():
        path = ARCHIVE / directory / f"{tag}_{suffix}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            records[(label, row["question_id"])] = row
    return records


def live(model, questions, ids):
    """Run both pipelines now, on the same frozen passages the benchmark used."""
    from grounded_qa.benchmark_adapters import baseline, isolated_pipeline
    from grounded_qa.benchmark_run import invoke
    from grounded_qa.team_grounding import build
    from scripts.run_benchmark import make_session

    evidence = json.loads((ARCHIVE / "team-grounded" / "retrieval.json").read_text(encoding="utf-8"))
    factories = {"baseline": baseline, "grounded": build}
    records = {}
    for label, (_, arm) in ARMS.items():
        pipeline = isolated_pipeline(make_session(model), factories[arm])
        for qid in ids:
            records[(label, qid)] = invoke(pipeline, "live-demo", model, arm, questions[qid], evidence[qid])
    return records


def show(label, row):
    print(f"\n  [{label}]")
    if row["status"] != "ok":
        print(wrap(f"ERROR: {row.get('error')}"))
        return
    answer = row["answer"]
    if isinstance(answer, str):
        print(wrap(answer))
        return
    if not answer["found"]:
        print(wrap("REFUSED: " + answer["text"]))
    else:
        print(wrap(answer["text"]))
        print(wrap(f'cites [{answer["citation_id"]}]: "{answer["quote"]}"'))
    for attempt in row.get("attempts", []):
        if attempt.get("validation") in ("unsupported", "invalid_citation", "malformed"):
            rejected = (attempt.get("candidate") or {}).get("text", attempt.get("raw"))
            print(wrap(f"(attempt {attempt['number']} rejected by the grounding check: {rejected!r})"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="granite3.3:8b", choices=["granite3.3:2b", "granite3.3:8b"])
    ap.add_argument("--questions", nargs="+", default=list(DEFAULT_QUESTIONS), metavar="ID")
    ap.add_argument("--live", action="store_true", help="call the model through Ollama instead of replaying")
    args = ap.parse_args()

    questions = load_questions()
    unknown = [qid for qid in args.questions if qid not in questions]
    if unknown:
        ap.error(f"unknown question id(s): {', '.join(unknown)} (see benchmark/*.json)")
    records = live(args.model, questions, args.questions) if args.live else archived(args.model)

    source = "live run" if args.live else "replayed from results/issue-15 (use --live to ask the model)"
    print(f"Model: {args.model}  |  {source}")
    for qid in args.questions:
        q = questions[qid]
        kind = "answerable" if qid.startswith("A") else "NOT answerable from the sources"
        print(f"\n{qid} ({kind}): {q['question']}")
        for label in ARMS:
            show(label, records[(label, qid)])


if __name__ == "__main__":
    main()
