# mellea-grounded-qa

## Grounded Q&A Assistant
Ask questions over a real set of documents and get answers that cite their source — and an honest "I don't know" when the answer isn't there, instead of a made-up one. Built with [Mellea](https://docs.mellea.ai).

**Setup:** Python 3.11+ pip install mellea A backend: Ollama running an IBM Granite model locally, or a hosted Granite endpoint

**Pick a document set:** the FIU course catalog / academic policies · a public product manual · government benefits or tax rules (e.g. IRS publications at `irs.gov`).

## Baseline ("before") pipeline

`grounded_qa/baseline.py` is a naive retrieve-then-answer pipeline with **no grounding**. It is the reference point the grounded assistant is measured against. It retrieves the top-k policy facts with BM25 (`grounded_qa/retrieval.py`), pastes them into the prompt, and takes a single generation. It does **not** instruct the model to stay within the documents, cite sources, or refuse. It also applies no retrieval threshold and uses no Mellea requirements, validation, or `grounding_context`.

```bash
pip install -r requirements.txt
ollama pull granite4.1:3b
python -m grounded_qa.baseline "What GPA triggers academic warning?"
python scripts/run_benchmark.py            # all 60 questions -> results/
```

`run_benchmark.py` writes per-question results to `results/<pipeline>_<model>.jsonl` and metrics to `.summary.json`. The metrics are retrieval recall, citation rate, false-refusal rate, and refusal/hallucination rate on unanswerables. Answer accuracy needs semantic grading: each record has a `correct` field to fill in. Refusals are detected with a regex heuristic, so spot-check the `refused` flag.

The grounded pipeline should reuse the same retriever, model, and `k`, so any score difference comes from grounding alone.

**Contribute:** fork, pick an issue, open a PR. Interface (CLI / notebook / web) is your team's choice.

## Grounding guardrail (Group 7)

Every answer cites the passage it came from, or says `not found in the sources`.

```text
Passage = {id, doc, text}
Answer  = {text, citation_id, quote, found}   # grounded_qa/schemas.py
```

### Setup and verification after cloning

Clone or check out the branch you want to test, then run these commands from
that checkout's root directory. The reviewed changes must be committed and
published by the contributor before another person can clone them from GitHub.
The tracked fixtures are sufficient; the full syllabus ZIP is not needed for
these checks.

Create an isolated environment (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

For later sessions, activate the existing environment without recreating it.
Git commands do not require activation. Mellea is pinned to 0.9.0; the other
dependencies use version ranges, so this is not a complete dependency lock.

**1. Offline automated tests — no Ollama required:**

```bash
python -m pytest -v --rootdir=.
```

Expected for this revision: `51 passed`. `--rootdir=.` keeps test discovery
configuration in this checkout even if it is nested inside another project.
These tests use scripted responses for semantic and integration checks; they
do not measure a real model's judgment accuracy.

**2. Labeled live grounding checks — Ollama required:**

Install Ollama from <https://ollama.com> if needed. Start the Ollama app, or
run `ollama serve` in a separate terminal and leave it running. If a server
is already running, use that server. In the activated project terminal:

```bash
ollama pull granite4.1:3b
ollama list
python -m grounded_qa.check_grounding
```

The pull downloads the model if it is not already available. Expected for the
recorded run: `8/8 live grounding checks passed`. Any unexpected verdict makes
this command exit with a nonzero status; backend errors also fail the command.
Keep the output if a case fails: real model judgments can vary.

**3. Generate actual answers with grounding enabled:**

```bash
python -m grounded_qa.grounding
```

This is a demonstration, not an automated pass/fail test. Inspect all four
answers. The credits and prerequisites questions are answerable from the
fixtures; the instructor and COP 3337 credits questions are not. Supported
answers should carry valid citations and exact quotes; missing-information
questions should return the standard refusal. The progress message `Sampling
was successful` can also mean the model produced a valid refusal; it does not
prove the question was answered correctly.

### Typed answer with citation (#10)

Assignment: [issue #10](https://github.com/swith004/mellea-grounded-qa/issues/10).
The deliverable is a lowercase `@generative` function returning a Pydantic
`Answer` with `text`, `citation_id`, `quote`, and `found`.

After setup, run the issue-specific offline checks and the ungrounded live demo:

```bash
python -m pytest -v --rootdir=. tests/test_answer_shapes.py
python -m grounded_qa.answer     # needs Ollama with granite4.1:3b
```

The four offline tests check fixture loading and unique IDs, passage formatting,
the standard refusal shape, and the existing retriever adapter. The scripted
integration tests described under #11 additionally exercise typed answer
generation through Mellea.

The live #10 demo generates answers to the credits, prerequisites, and instructor
questions. Inspect that all four answer fields are present. A successful answer
must have nonempty answer text, a supplied passage ID, and a supporting quote;
a refusal uses `found=false` and null citation/quote fields. This demo has no
automated pass/fail assertions. Its output shape alone does not prove that the
answer is supported; that is the purpose of #11.

Until retrieval is merged, answers come from three sample passages in
`data/fixtures/passages.jsonl`, copied from `CSCourseSyllabi/COP_3530.docx`
(syllabus dated May 17, 2024). The `fixture-` IDs are temporary and are not
the real passage IDs. `answer()` takes a `passages` list, so switching to
the shared retriever doesn't change the function.

Known gap: "Who teaches COP 3530?" gets a made-up answer with a real quote.
The grounding check (#11) and retry/refuse (#12) are meant to catch it.

Note (#11): in our test runs this question was refused, and an answer like that
is now rejected when `answer()` is called with `grounding_args()` (see below).

### Grounding check (#11)

Assignment: [issue #11](https://github.com/swith004/mellea-grounded-qa/issues/11).
The deliverable is a requirement checking support by the cited passage;
unsupported answers must be rejected.

```bash
python -m pytest -v --rootdir=. tests/test_grounding.py tests/test_grounding_integration.py
python -m grounded_qa.grounding    # needs Ollama with granite4.1:3b
python -m grounded_qa.check_grounding  # labeled live validator checks; nonzero exit on mismatch
```

Expected offline result for #11: `28 passed` (23 grounding tests and five
scripted pipeline tests). Together with #10's four tests, the #10–#11 checkpoint
has 32 tests; #12 adds 19 for a total of 51.

| Check | Where it is verified |
| --- | --- |
| Real citation and exact quote accepted; verbatim multiline quotes allowed | Offline citation tests |
| Unknown/missing ID, altered/missing/blank quote, empty answer, duplicate IDs rejected | Offline citation tests |
| Malformed output rejected and standard model refusal accepted | Offline requirement tests |
| Positive/negative semantic verdicts respected; judge receives the correct question and source in fresh context | Offline semantic-path tests |
| Judge failure never yields an accepted candidate | Offline semantic-path and pipeline tests |
| One attempt, correct strategy wiring, failed answer replaced by refusal | Offline strategy and pipeline tests |
| Actual Mellea typed generation through requirement validation to final answer/refusal | Scripted pipeline tests |
| Correct credits and prerequisites accepted by the real judge | Labeled live checks |
| Invented ID/quote/instructor, contradiction, extra claim, and wrong course rejected | Labeled live checks |
| Model-generated answers rather than fixed candidates | Live generation demo; manual inspection required |

`grounding_requirement(question, passages, backend)` in `grounded_qa/grounding.py`
passes an answer only if both checks hold:

1. `citation_id` is a real passage ID and `quote` is copied word for word from
   that passage (plain Python, no model call). Duplicate IDs are rejected.
   Quote matching is exact: changed case, whitespace, or punctuation fails.
   Successful answers must also contain nonempty answer text.
2. A judge call on the same model confirms the cited passage states the answer.

Every `Answer` field is now required (`citation_id` and `quote` can still be
null), so the model can't skip the citation.

Unsupported answers are rejected: an answer that fails the check comes back as
`not found in the sources`. Plain `answer(q)` is not checked; pass the
grounding arguments:

```python
answer(q, passages, m, **grounding_args(q, passages, m))
```

`grounding_args()` fills `answer()`'s `requirements` and `strategy` with the
check and `RefuseIfUngrounded`, a strategy that checks once and swaps a failed
answer for the refusal (Mellea's own strategies hand back the failed answer).
Repairing before refusing is implemented separately for #12 below.

Note: `RefuseIfUngrounded` and `grounding_args()` are only needed because the
check is plugged into `answer()` from outside. If `answer()` ran the grounding
check and refused on its own, neither would be needed.

#### How issue #11 was strengthened

Compared with the initial #11 implementation:

- Duplicate passage IDs are rejected before judging. Previously, the quote
  check could use the last passage with an ID while the judge used the first.
- The cited passage is resolved once and shared by both validation layers.
- Quotes must occur exactly in the source. Previously, matching ignored case,
  collapsed whitespace, and stripped punctuation from the quote's ends.
- Empty successful answer text is rejected before calling the judge.
- New tests exercise both semantic verdicts, the evidence passed to the judge,
  fresh judge context, and judge failures.
- Scripted integration tests run through Mellea's actual typed generation,
  requirement, and refusal strategy rather than mocking the strategy result.
- A runnable eight-case live check verifies real model verdicts separately
  from answer generation and reports failures with a nonzero exit status.

#### Validation coverage and limits

The offline tests cover citation validation, positive and negative semantic
verdicts, judge failures, and the complete Mellea generation/requirement/refusal
path using a scripted backend. They require no model or network access.

The live checks use eight labeled, fixed candidates: supported credits and
prerequisites, an invented ID, an invented quote, an invented instructor, a
contradiction, an unsupported additional claim, and a wrong-course answer.
They use the existing three syllabus passages and isolate validation from
answer generation. The `grounded_qa.grounding` demo separately generates answers.

LLM judging is fallible, including at temperature 0. Passing these smoke checks
does not establish a lower hallucination rate; that requires the shared
evaluation sets and baseline. A model refusal is accepted without assessing
whether the question was actually answerable. Backend failures must not be
interpreted as accepted answers. The #11 entry point checks once; use #12's
`repair_answer()` below for bounded repair before final refusal.

Validated locally on November 29, 2026 with Python 3.13.9, Mellea 0.9.0,
and Ollama `granite4.1:3b`:

- 32 offline tests passed, including scripted full-pipeline integration tests.
- All eight labeled live grounding checks passed.
- Live generation plus validation answered the COP 3530 credits question with
  a valid citation and quote, and refused the absent instructor question.
- A subsequent four-question generation demo refused the answerable
  prerequisites question. This is a known false refusal. The output alone does
  not identify whether quote integrity or semantic support caused rejection.
  Diagnose the rejected candidate and validation reason before claiming this
  case works; #12's retries may help, but do not guarantee a correct answer.

These are results from the recorded run, not guarantees of identical future
LLM outputs. The instructor generation already refused, while the fixed
invented-instructor candidate separately tested semantic rejection.

The fixture IDs remain temporary. Before retrieval integration, confirm Group
5's actual output: `Passage.from_retriever()` currently expects
`{file, chunk_id, text}`, whereas the course contract specifies `{id, doc, text}`.
For contract-shaped records, use `Passage.model_validate(record)` to preserve
the supplied stable IDs. The full syllabus ZIP stays outside Git; corpus
extraction is not required to validate these starting passages.

### Repair / refuse on unsupported answers (#12)

Assignment: [issue #12](https://github.com/swith004/mellea-grounded-qa/issues/12).
When grounding fails, repair within a sampling budget; if no supported answer
is produced, return `not found in the sources`.

```python
from grounded_qa.repair import repair_answer

result = repair_answer("How many credits is COP 3530?", loop_budget=3)
print(result.model_dump_json(indent=2))
```

`repair_answer(question, passages=None, m=None, *, loop_budget=3)` accepts the
same passages and session used by #10–#11. Omitting passages uses the three
syllabus fixtures. It preserves the shared four-field `Answer` shape.

- The budget is a positive integer counting total answer attempts, including
  the initial attempt: three means one initial attempt and at most two repairs.
- Every candidate must pass #11's citation and semantic support checks.
- Failed candidates and validation reasons are included in the next prompt.
  The strategy extends Mellea's `RejectionSamplingStrategy` through the existing
  refusal strategy. Feedback is attached to the generative action because
  `SimpleContext` does not forward conversation history. Mellea's generic
  `RepairTemplateStrategy` repairs `Instruction` objects, not this generative stub.
- A supported answer or a model-produced refusal stops the loop immediately.
- Exhausting the budget returns the standard refusal below, never a failed
  candidate. Judge calls are additional model calls, outside the answer-attempt
  count. Backend/parsing errors propagate instead of becoming accepted answers.
- A budget of one reproduces #11's single-attempt behavior. Its entry point
  and existing tests remain unchanged.

```json
{"text":"not found in the sources","citation_id":null,"quote":null,"found":false}
```

Run the issue-specific offline tests after the setup above:

```bash
python -m pytest -v --rootdir=. tests/test_repair.py
```

Expected: `19 passed`. They exercise the actual Mellea sampling loop using
scripted responses: early success, repair after citation/semantic failure,
feedback in the next prompt, success on the final attempt, exact budget limits
of one/two/three, semantic failures on an unanswerable question, immediate and
repaired refusals, invalid budgets, and a judge backend failure. Additional
checks verify rejection diagnostics and that the live scorer catches false
refusals and invented answers. The full #10–#12 suite is
`python -m pytest -v --rootdir=.` with 51 tests.

With Ollama running and `granite4.1:3b` installed, run actual generation:

```bash
python -m grounded_qa.repair
```

For automated live acceptance checks (including answerable questions), run:

```bash
python -m grounded_qa.check_repair --repeat 2
```

Expected: `8/8 live repair checks passed` for two runs of four questions. The
command checks expected answer facts, citations/quotes, and exact refusals.
It exits nonzero on a false refusal or an unexpected answer; backend errors
also fail the command. Expected facts are used only for scoring, never given
to the answering model. This is a small fixture smoke check, not a complete
semantic accuracy benchmark. Rejected attempts log the candidate and whether
the failure was citation/quote integrity or semantic support, so a recurring
prerequisites false refusal can be diagnosed from its actual validation reason.

This demo uses the same four questions as #11, now with at most three answer
attempts each. Credits and prerequisites are answerable from the fixtures;
the instructor and COP 3337 credit count are absent and should be refused.
Inspect the JSON and progress output. It is a manual demo, not an automated
accuracy benchmark. A false refusal can still occur; valid refusals stop
immediately, and a fallible judge is not made reliable merely by retrying.

The three fixtures and scripted cases verify the starting implementation.
Run the shared unanswerable evaluation set when Group 6 supplies it before
claiming the full issue acceptance criterion has been measured on that set.

Recorded local #12 verification on November 29, 2026: all 49 offline tests
passed. In the live demo, the credits answer passed on attempt one; the absent
instructor was refused on attempt one; the absent COP 3337 credit count was
refused after three rejected candidates. The answerable prerequisites question
also exhausted three attempts and was refused. That known false refusal
remains unresolved; these results verify bounded attempts and refusal on the
fixture's unanswerable questions, not accuracy across the full dataset.

Follow-up verification on November 29, 2026: all 51 offline tests passed.
The prerequisites question passed isolated diagnostics and then both complete
acceptance runs (`8/8 live repair checks passed`), with valid answers and exact
quotes. Both missing-information questions were refused in both runs. A
controlled live check injected an invalid first citation; Ollama repaired it
and produced a supported answer on attempt two. The original prerequisites
failure did not recur during these diagnostics, so its historical cause has
not been established. Keep it as an intermittent model-quality risk rather
than claiming it has been permanently eliminated. The automated live checker
now detects a recurrence, and rejection logs expose the candidate and reason.
