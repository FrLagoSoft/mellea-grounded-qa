"""Issue #8: the committed results table and the offline demo work without a model."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")


def test_results_md_matches_archives():
    result = run("scripts/results_table.py", "--check")
    assert result.returncode == 0, result.stderr


def test_offline_demo_shows_hallucination_and_refusal():
    result = run("-m", "grounded_qa.demo")
    assert result.returncode == 0, result.stderr
    assert "maximum of 90 credits" in result.stdout  # plain RAG hallucination on U012
    assert result.stdout.count("REFUSED: not found in the sources") >= 2
    assert "rejected by the grounding check" in result.stdout  # U015 repair


def test_offline_demo_rejects_unknown_question():
    assert run("-m", "grounded_qa.demo", "--questions", "Z999").returncode != 0
