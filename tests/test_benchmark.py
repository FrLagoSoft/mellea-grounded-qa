"""Exercise the benchmark offline. All generated response fixtures are synthetic."""

import csv
from types import SimpleNamespace

import pytest

from grounded_qa.benchmark_adapters import Response, baseline, isolated_pipeline, typed_pilot
from grounded_qa.benchmark_config import MODELS
from grounded_qa.benchmark_run import (
    digest, evaluation, locked_run, raw_path, read_json, read_records, read_run, run,
)
from grounded_qa.schemas import Answer, Passage
from scripts import grade_results, run_benchmark

ARMS = ("baseline", "grounded")


def run_fixture(directory, factory, *, split="pilot", provenance=None):
    return run(
        directory,
        split=split,
        source="synthetic-test",
        provenance=provenance or {"fixture": "offline"},
        arms=ARMS,
        make_pipeline=factory,
    )


def test_full_matrix_uses_identical_ordered_passages_and_never_passes_gold(tmp_path):
    calls = {}

    def factory(model, arm):
        observed = calls[model, arm] = {}

        def predict(question, passages):
            observed[question] = [(p.id, p.doc, p.text) for p in passages]
            assert len(passages) == 4
            if arm == "baseline":
                return Response("fake baseline", " fake baseline ")
            answer = Answer(text="fake grounded", citation_id=None, quote=None, found=True)
            return Response(answer, answer.model_dump(), [{"fixture": True}])

        return predict

    run_fixture(tmp_path, factory, split="full")
    manifest, evidence, questions = read_run(tmp_path)
    assert manifest["majority_voting"] is False
    assert manifest["models"] == list(MODELS)
    assert len(questions) == 60
    assert len(calls) == 4
    for (model, arm), observed in calls.items():
        records = read_records(raw_path(tmp_path, model, arm), manifest, model, arm, evidence)
        assert len(records) == 60
        assert list(observed) == [question["question"] for question in questions]
        assert observed == calls[MODELS[0], "baseline"]
        assert records[0]["raw_response"] == (
            " fake baseline " if arm == "baseline" else records[0]["answer"]
        )
    assert manifest["source"] == "synthetic-test"


def test_interrupt_resume_keeps_persisted_attempts_and_rejects_changed_provenance(tmp_path):
    calls = []

    def factory(model, arm):
        def predict(question, _passages):
            calls.append((model, arm, question))
            if len(calls) == 3:
                raise KeyboardInterrupt
            if arm == "baseline":
                return Response("fake text", "fake text")
            refusal = Answer.not_found()
            return Response(refusal, refusal.model_dump())

        return predict

    with pytest.raises(KeyboardInterrupt):
        run_fixture(tmp_path, factory)
    path = raw_path(tmp_path, MODELS[0], "baseline")
    before = path.read_text()
    assert len(before.splitlines()) == 2
    with pytest.raises(ValueError, match="provenance changed"):
        run_fixture(tmp_path, factory, provenance={"fixture": "changed"})
    run_fixture(tmp_path, factory)
    assert path.read_text().startswith(before)
    assert len(calls) == 17
    assert calls[2] == calls[3]

    with locked_run(tmp_path):
        with pytest.raises(ValueError, match="Run is in use"):
            run_fixture(tmp_path, factory)
    assert len(calls) == 17


def test_duplicate_raw_row_is_rejected(tmp_path):
    def factory(_model, _arm):
        def predict(_question, _passages):
            raise TimeoutError("synthetic failure")

        return predict

    run_fixture(tmp_path, factory)
    path = raw_path(tmp_path, MODELS[0], "baseline")
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], *lines]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        run_fixture(tmp_path, factory)


def test_grade_exports_blinded_review_and_reports_errors_separately(tmp_path):
    questions = {question["question"]: question for question in evaluation("pilot")}

    def factory(_model, arm):
        def predict(question, passages):
            qid = questions[question]["id"]
            if qid == "U015":
                raise TimeoutError("synthetic timeout")
            text = {"A001": "reference-equivalent", "A026": "source absence", "U001": "unsure, but 42"}[qid]
            if arm == "baseline":
                return Response(text, text)
            candidate = Answer(text=text, found=True, citation_id=passages[0].id, quote=passages[0].text)
            return Response(candidate, candidate.model_dump())

        return predict

    run_fixture(tmp_path, factory)
    path = tmp_path / "review.csv"
    grade_results.grade(tmp_path, path, prepare=True)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert "pipeline" not in reader.fieldnames
        assert "model" not in reader.fieldnames
        rows = list(reader)
    assert len(rows) == 12
    assert rows == sorted(rows, key=lambda row: row["review_id"])

    def save():
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=grade_results.REVIEW_FIELDS + grade_results.LABELS)
            writer.writeheader()
            writer.writerows(rows)

    for row in rows:
        qid = row["question_id"]
        row.update(
            correct=str(int(qid == "A001")),
            clean_refusal=str(int(qid == "A026")),
            unsupported_claims="42" if qid == "U001" else "",
            citation_valid=str(int(qid == "A001" and bool(row["citation_id"]))),
        )
    save()
    grade_results.grade(tmp_path, path, prepare=False)
    summary = read_json(tmp_path / "summary.json")
    assert summary["source"] == "synthetic-test"
    assert summary["complete_live_comparison"] is False
    assert len(summary["cells"]) == 4
    for cell in summary["cells"]:
        assert cell["correct_answer"] == {"n": 1, "of": 2, "rate": 0.5}
        assert cell["hallucination_unanswerable"] == {"n": 1, "of": 2, "rate": 0.5}
        assert cell["correct_refusal"] == {"n": 0, "of": 2, "rate": 0.0}
        assert cell["false_refusal"] == {"n": 1, "of": 2, "rate": 0.5}
        assert cell["unsupported_claims_any_question"] == {"n": 1, "of": 4, "rate": 0.25}
        assert cell["errors"] == {"n": 1, "of": 4, "rate": 0.25}
        assert cell["error_question_ids"] == ["U015"]
        assert cell["valid_citation"]["n"] == int(cell["pipeline"] == "grounded")

    with pytest.raises(ValueError, match="already exists"):
        grade_results.grade(tmp_path, path, prepare=True)
    removed = rows.pop()
    save()
    with pytest.raises(ValueError, match="Missing 1"):
        grade_results.grade(tmp_path, path, prepare=False)
    rows.append(removed)
    rows[0]["retrieved_passages"] = "unrelated evidence"
    save()
    with pytest.raises(ValueError, match="evidence columns changed"):
        grade_results.grade(tmp_path, path, prepare=False)


@pytest.mark.parametrize("answer", [
    Answer(text="Guess", found=True, citation_id="unknown", quote="policy"),
    Answer(text="Guess", found=True, citation_id="p1", quote="fabricated quotation"),
    Answer(text="Guess", found=True, citation_id="p1", quote=" "),
])
def test_invalid_typed_citation_cannot_receive_credit(answer):
    record = {"status": "ok", "question_id": "A001", "answer": answer.model_dump()}
    evidence = {"A001": [{"id": "p1", "text": "A real policy"}]}
    labels = {digest(record): {"citation_valid": True}}
    with pytest.raises(ValueError, match="exact quote"):
        grade_results.summarize_cell([record], {"A001": {"answerable": True}}, evidence, labels)


def test_mixed_guess_cannot_be_graded_as_clean_refusal():
    with pytest.raises(ValueError, match="Contradictory clean-refusal"):
        grade_results.parse_label({
            "review_id": "test",
            "answerable": "false",
            "correct": "0",
            "clean_refusal": "1",
            "unsupported_claims": "42",
            "citation_valid": "0",
            "review_note": "",
        })


def test_real_adapters_use_supplied_passages_and_reset_context(monkeypatch):
    calls = []

    class FakeSession:
        def instruct(self, prompt, *, strategy):
            calls.append((prompt, strategy))
            return SimpleNamespace(value=" raw baseline ")

        def reset(self):
            calls.append("reset")

    def typed(session, **kwargs):
        calls.append(kwargs)
        session.ctx = SimpleNamespace(as_list=lambda: [SimpleNamespace(value="raw typed output")])
        return Answer(text="no source, but maybe 42", citation_id=None, quote=None, found=False)

    monkeypatch.setattr("grounded_qa.answer.answer_from_passages", typed)
    passages = (Passage(id="p", doc="corpus/test.md", text="one policy"),)
    session = FakeSession()
    assert isolated_pipeline(session, baseline)("question", passages).raw_response == " raw baseline "
    candidate = isolated_pipeline(session, typed_pilot)("question", passages)
    assert candidate.answer.text == "no source, but maybe 42"
    assert candidate.raw_response == "raw typed output"
    assert calls[0] == ("Use the following context to answer the question.\n\nContext:\n- one policy\n\nQuestion: question", None)
    assert calls[2] == {"question": "question", "passages": "[p] one policy", "strategy": None}
    assert calls[1] == calls[3] == "reset"

    def fail(_session):
        def predict(_question, _passages):
            raise TimeoutError

        return predict

    with pytest.raises(TimeoutError):
        isolated_pipeline(session, fail)("question", passages)
    assert calls[-1] == "reset"


def test_full_cli_requires_grounded_adapter_before_contacting_ollama(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["run_benchmark.py"])
    monkeypatch.setattr(run_benchmark, "ollama_inventory", lambda: pytest.fail("unexpected network"))
    with pytest.raises(SystemExit, match="2"):
        run_benchmark.main()
    assert "requires --grounded-adapter" in capsys.readouterr().err


def test_adapter_provenance_includes_source_and_repair_policy(tmp_path, monkeypatch):
    path = tmp_path / "test_benchmark_plugin.py"
    path.write_text('REVISION = "dependency-revision"\nREPAIR_POLICY = "one retry then refuse"\ndef build(session):\n    return session\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    factory, identity = run_benchmark.load_grounded_factory("test_benchmark_plugin:build")
    assert factory("a session") == "a session"
    assert identity["revision"] == "dependency-revision"
    assert identity["repair_policy"] == "one retry then refuse"
    assert identity["source_sha256"] == run_benchmark.file_digest(path)


def test_mellea_transport_receives_pinned_options_and_typed_schema(monkeypatch):
    import functools
    import json

    import httpx
    import ollama

    from grounded_qa.benchmark_config import OPTIONS

    requests = []

    def handle(request):
        assert request.url.host == "127.0.0.1"
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"model": model} for model in MODELS]})
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content)
        requests.append(payload)
        content = (
            '{"result":{"text":"3 credits","citation_id":"policy-1","quote":"3 credits","found":true}}'
            if payload.get("format")
            else "3 credits"
        )
        return httpx.Response(200, json={
            "model": payload["model"],
            "message": {"role": "assistant", "content": content},
            "done": True,
        })

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(ollama, "Client", functools.partial(ollama.Client, transport=transport))
    monkeypatch.setattr(ollama, "AsyncClient", functools.partial(ollama.AsyncClient, transport=transport))
    passages = (Passage(id="policy-1", doc="policy.md", text="The course is 3 credits."),)
    for model in MODELS:
        session = run_benchmark.make_session(model)
        assert isolated_pipeline(session, baseline)("Credits?", passages).answer == "3 credits"
        typed = isolated_pipeline(session, typed_pilot)("Credits?", passages)
        assert typed.answer.citation_id == "policy-1"
        assert json.loads(typed.raw_response)["result"]["found"] is True
    assert [payload["model"] for payload in requests] == [MODELS[0]] * 2 + [MODELS[1]] * 2
    for payload in requests:
        assert {key: payload["options"][key] for key in OPTIONS} == OPTIONS
        assert sum("Credits?" in message.get("content", "") for message in payload["messages"]) == 1


def test_baseline_only_cli_uses_full_comparable_inputs(tmp_path, monkeypatch):
    observed = []
    monkeypatch.setattr("sys.argv", [
        "run_benchmark.py", "--baseline-only", "--out-dir", str(tmp_path),
    ])
    monkeypatch.setattr(run_benchmark, "ollama_inventory", lambda: {"fixture": "offline"})
    monkeypatch.setattr(run_benchmark, "make_session", lambda model: SimpleNamespace(model=model, reset=lambda: None))

    def fake_baseline(session):
        def predict(question, passages):
            observed.append((session.model, question, [p.id for p in passages]))
            return Response("synthetic text", "synthetic text")

        return predict

    def mark_synthetic(directory, **options):
        run(directory, **(options | {"source": "synthetic-test"}))

    monkeypatch.setattr(run_benchmark, "baseline", fake_baseline)
    monkeypatch.setattr(run_benchmark, "run", mark_synthetic)
    run_benchmark.main()

    manifest, evidence, questions = read_run(tmp_path)
    assert manifest["arms"] == ["baseline"]
    assert manifest["split"] == "full"
    assert manifest["provenance"]["grounded_adapter"] is None
    assert len(questions) == 60
    assert len(observed) == 120
    assert [q for _, q, _ in observed[:60]] == [q for _, q, _ in observed[60:]]
    assert [p for _, _, p in observed[:60]] == [p for _, _, p in observed[60:]]
    cells = grade_results.load_cells(tmp_path, manifest, evidence)
    assert all(len(rows) == 60 for rows in cells.values())

    review = tmp_path / "review.csv"
    grade_results.grade(tmp_path, review, prepare=True)
    with review.open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 120
