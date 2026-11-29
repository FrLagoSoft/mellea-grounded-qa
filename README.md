# mellea-grounded-qa

## Grounded Q&A Assistant
Ask questions over a real set of documents and get answers that cite their source — and an honest "I don't know" when the answer isn't there, instead of a made-up one. Built with [Mellea](https://docs.mellea.ai).

**Setup:** Python 3.11+ pip install mellea A backend: Ollama running an IBM Granite model locally, or a hosted Granite endpoint

**Pick a document set:** the FIU course catalog / academic policies · a public product manual · government benefits or tax rules (e.g. IRS publications at `irs.gov`).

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

Expected for this revision: `32 passed`. `--rootdir=.` keeps test discovery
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
scripted pipeline tests). Together with #10's four tests, the full suite has 32.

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
Repairing before refusing is #12.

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
interpreted as accepted answers. Retry/repair before final refusal remains #12.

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
