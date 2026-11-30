"""Exercise real Mellea requirements and repair over a fake Ollama transport."""

import functools
import json

import httpx
import ollama
import pytest

from grounded_qa.benchmark_adapters import isolated_pipeline
from grounded_qa.benchmark_run import invoke
from grounded_qa.experimental_grounding import build
from grounded_qa.schemas import Answer
from scripts.run_benchmark import make_session

MODEL = "granite3.3:2b"
QUESTION = {"id": "fixture", "question": "What is the appeal filing deadline?", "expected_answer": "GOLD-SECRET"}
HITS = [
    {"id": "p1", "doc": "policy.md", "text": "An appeal must be filed within ten working days."},
    {"id": "p2", "doc": "policy.md", "text": "A reinstated student returns on probation."},
]


def answer(text="Ten working days.", citation_id="p1", quote="ten working days"):
    return Answer(text=text, citation_id=citation_id, quote=quote, found=True).model_dump_json()


REFUSAL = Answer.not_found().model_dump_json()
SPAN = '{"span":"within ten working days"}'
PASS = '{"answers_question": true, "material_claims_supported": true, "reason": "The cited passage gives the filing deadline."}'
FAIL = '{"answers_question": false, "material_claims_supported": true, "reason": "The cited text does not support the answer to this question."}'


@pytest.fixture
def execute(monkeypatch):
    def run(responses):
        pending = iter(responses)
        requests = []

        def handle(request):
            if request.url.path == "/api/ps":
                return httpx.Response(200, json={"models": []})
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"model": MODEL}]})
            assert request.url.path == "/api/chat"
            payload = json.loads(request.content)
            assert "GOLD-SECRET" not in json.dumps(payload)
            requests.append(payload)
            response = next(pending)
            if response is None:
                return httpx.Response(500, json={"error": "synthetic backend failure"})
            return httpx.Response(200, json={
                "model": MODEL, "message": {"role": "assistant", "content": response}, "done": True,
            })

        transport = httpx.MockTransport(handle)
        monkeypatch.setattr(ollama, "Client", functools.partial(ollama.Client, transport=transport))
        monkeypatch.setattr(ollama, "AsyncClient", functools.partial(ollama.AsyncClient, transport=transport))
        session = make_session(MODEL)
        result = invoke(isolated_pipeline(session, build), "test", MODEL, "experimental-grounded", QUESTION, HITS)
        assert next(pending, "_consumed") == "_consumed"
        return result, requests

    return run


def test_valid_answer_and_independent_cited_passage_validation(execute):
    result, requests = execute([answer(), SPAN, PASS])
    assert result["status"] == "ok"
    assert result["answer"]["text"] == "Ten working days."
    assert result["attempts"][0]["validation"] == "supported"
    assert result["attempts"][0]["judge_s"] >= 0
    assert "reinstated" not in json.dumps(requests[1])
    assert "ten working days" in json.dumps(requests[1])
    assert "candidate" not in json.dumps(requests[1])


@pytest.mark.parametrize("invalid, reason", [
    (answer(citation_id="missing"), "unknown_citation"),
    (answer(quote="Ten Working Days"), "invalid_quote"),
    (answer(quote=" "), "invalid_quote"),
    ('{"found":false,"text":"Maybe tomorrow.","citation_id":null,"quote":null}', "invalid_shape"),
    ("not JSON", "malformed"),
])
def test_invalid_outputs_trigger_feedback_driven_repair(execute, invalid, reason):
    result, requests = execute([invalid, answer(), SPAN, PASS])
    assert result["status"] == "ok"
    assert [a["validation"] for a in result["attempts"]] == [reason, "supported"]
    assert result["attempts"][1]["repair"]
    assert result["attempts"][0]["reason"] in json.dumps(requests[1])
    assert all("p1" in json.dumps(request) for request in requests[:2])


@pytest.mark.parametrize("unsupported", [
    answer("On probation.", "p2", "returns on probation"),
    answer("Ten working days, and you will receive an email."),
])
def test_authentic_irrelevant_quote_and_unsupported_claims_can_exhaust(execute, unsupported):
    span = SPAN if Answer.model_validate_json(unsupported).citation_id == "p1" else '{"span":null}'
    attempt = [unsupported, span, FAIL] if span == SPAN else [unsupported, span]
    result, requests = execute(attempt * 2)
    assert result["status"] == "ok"
    assert result["answer"] == Answer.not_found().model_dump()
    assert [a["validation"] for a in result["attempts"]] == ["unsupported", "unsupported"]
    assert result["attempts"][-1]["outcome"] == "exhausted"
    assert result["attempts"][0]["reason"] in json.dumps(requests[len(attempt)])
    assert len(requests) == 2 * len(attempt)


def test_model_refusal_does_not_require_a_judge(execute):
    result, requests = execute([REFUSAL])
    assert result["answer"] == Answer.not_found().model_dump()
    assert result["attempts"][0]["outcome"] == "model_refusal"
    assert len(requests) == 1


@pytest.mark.parametrize("responses, statuses", [
    (["malformed", "still malformed"], ["malformed", "malformed"]),
    ([None], []),
    ([answer(), None], ["judge_error"]),
    ([answer(), SPAN, '{"answers_question":"maybe","material_claims_supported":true,"reason":"unknown"}'], ["judge_error"]),
    ([answer(citation_id="invalid"), None], ["unknown_citation"]),
])
def test_technical_errors_are_logged_and_not_counted_as_refusals(execute, responses, statuses):
    result, _ = execute(responses)
    assert result["status"] == "error"
    assert "answer" not in result
    assert [a["validation"] for a in result["attempts"]] == statuses


def test_saved_baseline_compatibility_and_frozen_evidence(monkeypatch, tmp_path):
    from scripts import run_benchmark

    source_paths = {
        f"grounded_qa/{name}.py": name
        for name in ("baseline", "benchmark_config", "benchmark_adapters", "retrieval", "schemas")
    }
    shared = {
        "backend": "mock backend", "packages": {}, "python": "mock python",
        "context_type": "simple", "request_timeout_s": 120, "source_sha256": source_paths,
    }
    manifest = {
        "source": "live-ollama", "split": "full", "arms": ["baseline"],
        "options": run_benchmark.OPTIONS, "top_k": run_benchmark.TOP_K,
        "majority_voting": False, "run_id": "original-run", "retrieval_sha256": "original-evidence",
        "provenance": shared,
    }
    evidence = {"fixture": HITS}
    monkeypatch.setattr(run_benchmark, "read_run", lambda path: (manifest, evidence, [QUESTION]))
    monkeypatch.setattr(run_benchmark, "read_records", lambda *args: [{"status": "ok"}])
    current = dict(shared)
    assert run_benchmark.reuse_baseline(tmp_path, current) is evidence
    assert current["baseline_run_id"] == "original-run"
    with pytest.raises(ValueError, match="provenance differs for backend"):
        run_benchmark.reuse_baseline(tmp_path, {**shared, "backend": "different model digest"})


def test_repair_summary_separates_evidence_exhaustion_and_technical_failure():
    from scripts.compare_experiment import repair_metrics

    records = [
        {"attempts": [{"validation": "canonical_refusal", "judge_used": False, "outcome": "model_refusal"}]},
        {"attempts": [
            {"validation": "unsupported", "judge_used": True, "judge_calls": [{}]},
            {"validation": "supported", "judge_used": True, "judge_calls": [{}, {}], "outcome": "supported"},
        ]},
        {"attempts": [
            {"validation": "invalid_quote", "judge_used": False},
            {"validation": "unsupported", "judge_used": True, "judge_calls": [{}, {}], "outcome": "exhausted"},
        ]},
        {"attempts": [{"validation": "unknown_citation", "judge_used": False, "outcome": "technical_error"}]},
    ]
    metrics = repair_metrics(records)
    assert metrics["initial_rejections"] == 3
    assert metrics["repairs_attempted"] == 3
    assert metrics["repairs_with_accepted_output"] == 1
    assert metrics["exhaustion_refusals"] == 1
    assert metrics["judge_calls"] == 5
