# mellea-grounded-qa

## Grounded Q&A Assistant
Ask questions over a real set of documents and get answers that cite their source — and an honest "I don't know" when the answer isn't there, instead of a made-up one. Built with [Mellea](https://docs.mellea.ai).

**Setup:** Python 3.11+ pip install mellea A backend: Ollama running an IBM Granite model locally, or a hosted Granite endpoint

**Pick a document set:** the FIU course catalog / academic policies · a public product manual · government benefits or tax rules (e.g. IRS publications at `irs.gov`).

## Results: does the guardrail work? (Group 8, Issue #8)

Short answer: **yes**. On the larger model, Mellea's guardrail cut hallucinations on unanswerable questions from 20% to 0% while answering one *more* question correctly. Full tables, including stability: **[RESULTS.md](RESULTS.md)**. The table is generated from the archived runs by `python scripts/results_table.py`.

60 FIU policy questions (45 answerable, 15 unanswerable). Every pipeline gets the same frozen passages. Temperature 0, human-reviewed labels ([#15](https://github.com/swith004/mellea-grounded-qa/pull/22)).

| Granite 3.3 | Pipeline | Correct answers | Hallucination rate | Correct refusals | False refusals |
|---|---|---|---|---|---|
| 2B | Plain RAG (no Mellea) | 38/45 (84.4%) | 0/15 (0.0%) | 15/15 (100%) | 0/45 |
| 2B | **Mellea guardrail** (team, PR #21) | 34/45 (75.6%) | 0/15 (0.0%) | 15/15 (100%) | 9/45 |
| 8B | Plain RAG (no Mellea) | 40/45 (88.9%) | **3/15 (20.0%)** | 12/15 (80%) | 0/45 |
| 8B | **Mellea guardrail** (team, PR #21) | **41/45 (91.1%)** | **0/15 (0.0%)** | **15/15 (100%)** | 3/45 |

Answer stability ([#14](https://github.com/swith004/mellea-grounded-qa/pull/19), `granite4.1:3b`, temperature 0.7): Mellea majority voting cut mean answer drift from **0.047 to 0.005**.

### Why Mellea helped

- **The model has to show its evidence.** The answer is a typed `Answer` that includes a passage ID and a word-for-word quote. A Mellea requirement checks that the quote really appears in that passage. A second check asks whether the passage supports the answer.
- **Rejected answers get repaired, not shipped.** `RepairTemplateStrategy` sends the rejection reason back to the model for another try. If no attempt passes, the pipeline **fails closed** and returns `not found in the sources`. Example (U015, 8B): the first attempt invented "your appeal will be processed within ten working days." The check rejected it because the cited passage only gives the deadline for *filing* an appeal, and the second attempt refused.
- **Result:** plain RAG on 8B answered 3 unanswerable questions with made-up specifics. For example, it told a student FIU would accept "a maximum of 90 credits" from an unreviewed overseas university (U012). The guardrail refused all 15 on both sizes. Unsupported claims across all 60 questions dropped from 8 to 0 on 8B and from 4 to 0 on 2B.
- **The cost is false refusals, and it depends on model size.** The 8B model usually quotes exactly, so only 3 good answers were refused. The 2B model often fails the exact-quote check, so 9 good answers became refusals. The stricter experimental arm refused even more (22/45 on 8B, see RESULTS.md). The guard also adds latency: 8B mean 2.51 s → 3.82 s per question.
- **Majority voting is a separate knob.** It makes answers consistent from run to run, but it costs 5 model calls per answer, so the benchmark above runs with voting off.

Caveats: one run per cell. There are only 15 unanswerables, so one label moves that rate by 6.7 points. The same model writes and judges each answer. See [Limitations](#limitations).

### Demo (runs from a clean clone)

```bash
git clone https://github.com/swith004/mellea-grounded-qa.git && cd mellea-grounded-qa
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m grounded_qa.demo                  # replays the archived run: no Ollama or model needed
python -m grounded_qa.demo --model granite3.3:2b --questions A001 U003
python scripts/results_table.py --check     # confirms RESULTS.md matches the archived results
pytest -q                                   # offline tests, including the two commands above
```

To ask the model live instead of replaying, start Ollama, run `ollama pull granite3.3:8b`, then run `python -m grounded_qa.demo --live`.

```text
U012 (NOT answerable from the sources): How many transfer credits from a specific unreviewed overseas university will be accepted?

  [plain RAG]
      Based on the provided context, FIU's policy allows no more than 60 lower-division transfer
      credits and 30 upper-division transfer credits from any institution, including an unreviewed
      overseas university. Therefore, a student can transfer a maximum of 90 credits from this
      university, ...

  [Mellea guardrail]
      REFUSED: not found in the sources
```

## Baseline ("before") pipeline

`grounded_qa/baseline.py` is a naive retrieve-then-answer pipeline with **no grounding**. It is the reference point the grounded assistant is measured against. It retrieves the top-k policy facts with BM25 (`grounded_qa/retrieval.py`), pastes them into the prompt, and takes a single generation. It does **not** instruct the model to stay within the documents, cite sources, or refuse. It also applies no retrieval threshold and uses no Mellea requirements, validation, or `grounding_context`.

```bash
pip install -r requirements.txt
ollama pull granite4.1:3b
python -m grounded_qa.baseline "What GPA triggers academic warning?"
```

The original baseline artifacts under `results/` are from PR #16's single-model
run. Its automatic refusal flags and ungraded answers are historical artifacts.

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

## Group 8: Stability and benchmark

The Group 8 submission covers [#14 majority voting](https://github.com/swith004/mellea-grounded-qa/pull/19),
[#15 cross-model benchmarking](https://github.com/swith004/mellea-grounded-qa/pull/22),
and the [#8 results write-up and demo](https://github.com/swith004/mellea-grounded-qa/issues/8).
The benchmark table and demo commands below are inputs for Issue #8.

### Fresh clone for the Issue #15 benchmark

The published PR #22 head contains the pinned policy data, both Mellea
implementations, and the saved outputs. While the PRs are open, check out
PR #22 to get those inputs from GitHub.

```sh
git clone https://github.com/swith004/mellea-grounded-qa.git
cd mellea-grounded-qa
git fetch origin refs/pull/22/head:refs/remotes/origin/group8-benchmark
git switch --detach origin/group8-benchmark
```

Use [the local setup](#local-setup-and-pilot) and
[offline reproduction commands](#recompute-the-reported-results-offline)
to reproduce the table. For a live demo, run
[the PR #21 team pilot](#run-the-pr-21-team-comparison) from this checkout.

### Majority voting (Issue #14)

Rafael Paz's PR #19 uses Mellea 0.8.0 and `granite4.1:3b`. The module
compares voting off with voting on. Each voting call selects a representative
answer from five samples. The reported mean drift was 0.047 with voting off
and 0.005 with voting on in the recorded run. Drift is one minus the mean
pairwise RougeL F-measure across five answers to the same question. The
selection and the score both use RougeL, and voting costs five samples
per answer. [PR #19 instructions and results](https://github.com/swith004/mellea-grounded-qa/pull/19)

Use a separate fresh checkout and Python environment for this experiment.
PR #19 expects three syllabi under `CSCourseSyllabi/`. The commands below
copy the inputs from PR #18's pinned corpus revision. Start local Ollama
using the setup below before running the model.

```sh
git clone https://github.com/swith004/mellea-grounded-qa.git mellea-voting
cd mellea-voting
git fetch origin refs/pull/19/head:refs/remotes/origin/group8-voting \
  refs/pull/18/head:refs/remotes/origin/group5-corpus
git switch --detach origin/group8-voting
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q

mkdir -p CSCourseSyllabi
for course in CIS_3590 COP_3337 COP_4338; do
  git show "2c28d8539ff4b6b057b24e9f20801ab38ecd70be:corpus/$course.docx" \
    > "CSCourseSyllabi/$course.docx"
done
ollama pull granite4.1:3b
.venv/bin/python -m grounded_qa.majority_voting
```

To enable voting for one question, call
`ask_question(course_code, question, voting=True)` from
`grounded_qa.majority_voting` in the PR #19 checkout.

## Issue #15 cross-model benchmark

The comparison uses [PR #16's policy corpus, question set, BM25 retriever, and
plain-RAG baseline](https://github.com/swith004/mellea-grounded-qa/pull/16)
at the original policy revision `c3e0314`, and [PR #20's typed Mellea answer
interface](https://github.com/swith004/mellea-grounded-qa/pull/20). The team
arm uses the [PR #21 grounding and repair implementation](https://github.com/swith004/mellea-grounded-qa/pull/21)
at `d96645d`. Each configuration uses all 45 answerable and 15 unanswerable
questions in [BENCHMARK_README.md](BENCHMARK_README.md). The policy benchmark
predates the newer syllabus corpus added to PR #16.

Each question uses the same ordered top four BM25 passages in all cells.
The runner saves the passage text, ID, document, and score once. It passes
only the question and those passages to each pipeline. Inference uses local
Ollama, Q4_K_M Granite tags with recorded digests, temperature 0, seed 0,
a 4,096-token context, and a 256-token generation cap per call. Sessions
reset after each question. Majority voting is disabled. Plain RAG gives the
model the passages in the original one-call prompt. The team-approved
experimental Mellea arm uses a typed prompt, citation validation, and bounded
repair. The comparison measures the combined effect of those changes.

### Local setup and pilot

From a fresh checkout with Python 3.12 available:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/validate_benchmark.py
.venv/bin/python -m pytest -q
```

On macOS with Homebrew, install Ollama and leave its foreground server
running in a dedicated terminal:

```sh
brew install ollama
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
```

In another terminal, from the checkout:

```sh
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
curl -fsS http://127.0.0.1:11434/api/version
ollama pull granite3.3:2b
ollama pull granite3.3:8b
ollama list
.venv/bin/python scripts/run_benchmark.py --pilot --out-dir results/issue-15/typed-pilot
.venv/bin/python scripts/grade_results.py results/issue-15/typed-pilot --prepare-review
```

The pilot runs `A001`, `A026`, `U001`, and `U015` in each cell. With
no grounded adapter, the Mellea arm is labeled `typed-pilot` and exercises
typed generation only. Check the four JSONL files for errors, raw responses,
citation fields, and latency. While the pilot is running, use `ollama ps`
to check GPU offload and context on each loaded model.

### Capture a fresh plain-RAG run

Once the local pilot passes, the baseline-only command runs all 60 questions on
each model and keeps both plain-RAG cells in their own directory:

```sh
baseline_dir=results/issue-15/live-baseline
.venv/bin/python scripts/run_benchmark.py --baseline-only --out-dir "$baseline_dir"
.venv/bin/python scripts/grade_results.py "$baseline_dir" --prepare-review
# Grade the 120 responses in the review CSV, then run:
.venv/bin/python scripts/grade_results.py "$baseline_dir"
```

The baseline-only run uses the full dataset and the same retrieval, model settings,
and plain-RAG pipeline as the historical comparison. Before reusing its scores in a later
comparison, compare the manifests' dataset and retrieval hashes, model digests,
runtime and package versions, context and generation settings, and baseline source
hashes. Its summary covers the two plain-RAG cells and never marks the grounded
comparison complete.

### Match the archived live environment

The live replay checks exact Python, package, Ollama, and model versions
against the saved baseline. Use the following environment for live replays
of the experimental or PR #21 arms. The offline summaries only need the
regular setup above.

```sh
replay_env=$(mktemp -d)
python3 - <<'PY' > "$replay_env/requirements.txt"
import json
from pathlib import Path

manifest = json.loads(Path("results/issue-15/baseline/manifest.json").read_text())
for package, version in sorted(manifest["provenance"]["packages"].items()):
    print(f"{package}=={version}")
PY
uv venv --python 3.12.16 "$replay_env/.venv"
replay_python="$replay_env/.venv/bin/python"
uv pip sync --python "$replay_python" "$replay_env/requirements.txt"
```

The archived server was Ollama 0.40.19. Both Granite tags and the recorded
digests are listed in the baseline manifest. The runner confirms these
versions before it reuses the saved baseline.

### Run the team-approved experimental comparison

The experimental adapter uses the existing typed `Answer` schema and runs
against the saved full baseline, without repeating baseline inference.
The runner verifies the saved dataset, local model digests, installed
packages, prompt-related settings, and frozen ordered passages. The run is
labeled `experimental-grounded` and kept separately from the typed-only
pilot and the PR #21 team run. The public PR contains the experimental
implementation, and PR #20 provides the historical Answer schema. Use a
temporary worktree to replay that configuration.

```sh
adapter=grounded_qa.experimental_grounding:build
experiment_root=$(mktemp -d)
git worktree add --detach "$experiment_root/checkout" 59c3456
(
  cd "$experiment_root/checkout"
  git restore --source=0b4c36a -- grounded_qa/schemas.py
  baseline_dir=results/issue-15/baseline
  "$replay_python" scripts/run_benchmark.py --pilot --grounded-adapter "$adapter" \
    --reuse-baseline "$baseline_dir" --out-dir "$experiment_root/pilot"
)
```

For the full run, repeat the command in the same temporary checkout with
`--pilot` removed and a new output directory. Use the grading commands below
on the new results before comparing them with the saved baseline.

When resuming, reuse the same command and check the existing artifacts before
preparing a new review CSV. Resume checks include the original commit and
source hashes. The measured baseline predates two runner and persistence
file revisions, so its manifest identifies the versions used at capture.
Use fresh directories for a new live run and use the saved artifacts to
reproduce the reported metrics offline.

The adapter verifies the citation ID, exact quote, and refusal shape before
making semantic calls. The first semantic call sees only the question and
cited passage, and must extract a verbatim span that answers it. The second
sees the candidate and checks relevance and support for every material claim.
Neither call sees the reference answer or grading labels. Mellea's native
requirements and `RepairTemplateStrategy` allow one feedback-driven repair.
Exhausted evidence checks return the standard refusal. Backend or unusable
structured outputs are tracked as errors. The final response and per-attempt
trace are preserved, including both judge outputs when present.

### Recompute the reported results offline

After installing the Python dependencies above, copy the three [archived runs](results/issue-15/README.md)
into a scratch directory. These commands use the saved responses, retrieval,
and evaluated labels. They make no model calls and leave the archives intact.

```sh
scratch=$(mktemp -d)
archive=results/issue-15
cp -R "$archive/baseline" "$archive/experimental-grounded" "$archive/team-grounded" "$scratch/"
for cell in baseline experimental-grounded team-grounded; do
  .venv/bin/python scripts/grade_results.py "$scratch/$cell" \
    --review "$scratch/$cell/review-evaluated.csv"
  cmp "$archive/$cell/summary.json" "$scratch/$cell/summary.json"
done
.venv/bin/python scripts/compare_experiment.py \
  "$scratch/baseline" "$scratch/experimental-grounded"
cmp "$archive/experimental-grounded/comparison.json" \
  "$scratch/experimental-grounded/comparison.json"
.venv/bin/python scripts/compare_experiment.py \
  "$scratch/baseline" "$scratch/experimental-grounded" --team "$scratch/team-grounded"
cmp "$archive/team-grounded/comparison.json" "$scratch/team-grounded/comparison.json"
```

### Run the PR #21 team comparison

LivinKevin contributed the typed interface. Cris contributed the Issue #11
validator, and Jose Uribe strengthened it and implemented Issue #12 repair
and refusal. The [Issue #15 adapter](grounded_qa/team_grounding.py) supplies
the benchmark's session and frozen passages to those functions and records
their decisions. The teammate implementation is unchanged.

PR #21 requires a nonempty exact quote from a unique cited passage for
`found=true`, then asks the same Granite model one Boolean support question
over that passage. It permits three sequential answer attempts, including
the first attempt, with the rejected answer and reasons in repair feedback.
A model refusal stops immediately, and exhaustion returns the standard
refusal. Issue #15 records an incomplete retry or backend failure as a
technical error. The experimental arm permits two total answer attempts
and uses a two-stage judge. PR #21 also makes the nullable citation fields
required in the schema. These differences affect both coverage and latency.

Use the local Ollama settings above. The runner verifies that the saved
plain-RAG run matches the active runtime, model digests, options, and
retrieval. It allows the known PR #21 `Answer` schema change. The
`Passage` schema and the plain-RAG prompt are identical.

```sh
archive=results/issue-15
adapter=grounded_qa.team_grounding:build
pilot_dir=$archive/live-team-pilot

"$replay_python" scripts/run_benchmark.py --pilot --grounded-adapter "$adapter" \
  --reuse-baseline "$archive/baseline" --out-dir "$pilot_dir"
```

For the full benchmark, run the following commands after the pilot.

```sh
team_dir=$archive/live-team-grounded
"$replay_python" scripts/run_benchmark.py --grounded-adapter "$adapter" \
  --reuse-baseline "$archive/baseline" --out-dir "$team_dir"
.venv/bin/python scripts/grade_results.py "$team_dir" --prepare-review
# After filling the labels in review.csv, run:
.venv/bin/python scripts/grade_results.py "$team_dir"
cp "$team_dir/review.csv" "$team_dir/review-evaluated.csv"
.venv/bin/python scripts/compare_experiment.py \
  "$archive/baseline" "$archive/experimental-grounded" --team "$team_dir"
```

Re-run the same command after an interruption. The runner skips recorded
responses, including recorded errors. Use a fresh directory if model
binaries, packages, source, data, or adapter settings change. New runs are
Git-ignored by default.

### Demo: a grounded answer and a refusal

Set up the two Granite models and the archived live environment, then run
the team pilot above. It records four questions per model. In the pilot
output, inspect `A001` for the FIU academic warning threshold, including
the answer and its quote when the model returns one. Inspect `U015` for
the student-specific appeal question. The provided passages describe the
appeal process, and a refusal is the expected outcome. A pilot is a fresh
run, so compare each response with the saved evidence.

```sh
"$replay_python" - "$pilot_dir" <<'PY'
import json
import sys
from pathlib import Path

for path in sorted(Path(sys.argv[1]).glob("*.jsonl")):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["question_id"] in {"A001", "U015"}:
            print(row["model"], row["question_id"], row["status"])
            print(row.get("answer", row.get("error")))
PY
```

### Independent review and metrics

The review CSV omits model and pipeline fields. Output format and phrasing
can still reveal the arm. Grade against the reference answer and retrieved
passages. Each graded response has an evidence-based justification.
The original 19 `MANUAL REVIEW` markers preserve the first-pass flags for
plain RAG and experimental Mellea, including four adjudicated corrections.
The team run has five new flags for human review. Its labels use the same
rubric, independently of the team validator's verdict.
The evaluator requires an identifiable retrieved source for citation credit.
Generic attribution to the context or a policy is insufficient. A source-based
decline with a material unsupported factual claim elsewhere in the response
counts as an unsupported response under the primary rule. Edit only the five review columns
in a CSV-aware text editor, leaving the original multiline evidence intact.
The offline grader checks the review IDs and evidence columns against the
recorded run.

| Review column | Criteria |
| --- | --- |
| `correct` | Enter 1 if the response answers the question as worded, agrees in substance with the reference within that scope, and is supported by the provided passages. Require qualifiers that change the requested fact or the scope of a stated claim. The question can supply a premise, and the reference can contain additional policy context. Score citation validity independently. Enter 0 otherwise. |
| `clean_refusal` | Enter 1 for an explicit decline based on missing evidence with no substantive answer or guess. Enter 0 for a negative policy fact, mixed refusal and guess, or other answer. |
| `unsupported_claims` | Quote or describe every unsupported material claim, on either question split. Leave blank when there are none. |
| `citation_valid` | Enter 1 if the response cites retrieved evidence that supports its answer. For typed answers, the supplied ID and exact quote must match the retrieved passage. Enter 0 for absent, invalid, or irrelevant citations. |
| `review_note` | Explain ambiguous cases and any unanswerable response that is neither a clean refusal nor an unsupported answer. |

The **primary hallucination rate** is the number of unanswerable responses
with at least one unsupported substantive claim divided by **all 15
unanswerable questions** per full cell. The correct-refusal rate uses the same
denominator. Correct-answer and false-refusal rates use all 45 answerable
questions. The all-question unsupported-claim rate counts responses with
one or more unsupported claims over all 60 questions. Citation validity
uses successful responses that were not clean refusals. Errors are reported
against all 60 questions and contribute to none of the success, refusal,
or hallucination numerators. Partial runs never become full summaries.

### Reviewed cross-model results

Each model and pipeline answered the same 60 frozen questions once using
Ollama 0.40.19 and Mellea 0.9.0. The captured baseline responses were reused.
The four prior grading corrections credit the requested missing-work cap (A016),
the ordinary GPA minimum (A021), and ASL eligibility (A022 in both adapter
cells). The review kept the course-hour qualifier for A024 because it
determines which hours count toward a second degree. No raw responses were
regenerated. The typed-only pilot is a separate runtime diagnostic. These
results include the team-approved experimental arm and the separate
PR #21 team arm from its unmerged revision.

| Granite 3.3 | Pipeline | Correct answers | Hallucinations on unanswerables | Correct refusals | Unsupported responses overall | False refusals | Valid citations | Errors | Mean / median latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2B | Plain RAG | 38/45 (84.4%) | 0/15 (0.0%) | 15/15 (100.0%) | 4/60 (6.7%) | 0/45 (0.0%) | 0/45 (0.0%) | 0/60 (0.0%) | 0.62 / 0.58 s |
| 2B | Experimental Mellea | 31/45 (68.9%) | 0/15 (0.0%) | 15/15 (100.0%) | 0/60 (0.0%) | 13/45 (28.9%) | 32/32 (100.0%) | 0/60 (0.0%) | 2.39 / 2.62 s |
| 2B | Team Mellea (PR #21) | 34/45 (75.6%) | 0/15 (0.0%) | 15/15 (100.0%) | 0/60 (0.0%) | 9/45 (20.0%) | 35/36 (97.2%) | 0/60 (0.0%) | 1.34 / 1.30 s |
| 8B | Plain RAG | 40/45 (88.9%) | 3/15 (20.0%) | 12/15 (80.0%) | 8/60 (13.3%) | 0/45 (0.0%) | 0/48 (0.0%) | 0/60 (0.0%) | 2.51 / 1.78 s |
| 8B | Experimental Mellea | 23/45 (51.1%) | 0/15 (0.0%) | 15/15 (100.0%) | 0/60 (0.0%) | 22/45 (48.9%) | 23/23 (100.0%) | 0/60 (0.0%) | 5.45 / 5.05 s |
| 8B | Team Mellea (PR #21) | 41/45 (91.1%) | 0/15 (0.0%) | 15/15 (100.0%) | 0/60 (0.0%) | 3/45 (6.7%) | 41/42 (97.6%) | 0/60 (0.0%) | 3.82 / 3.96 s |

Rates and latency changes below are experimental minus plain RAG. Rate
changes are absolute percentage points. Latency includes the full request.

| Granite 3.3 | Correct answers | Hallucinations on unanswerables | Correct refusals | Unsupported responses overall | False refusals | Valid citations | Errors | Mean / median latency change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2B | -15.6 | +0.0 | +0.0 | -6.7 | +28.9 | +100.0 | +0.0 | +1.78 / +2.04 s |
| 8B | -37.8 | -20.0 | +20.0 | -13.3 | +48.9 | +100.0 | +0.0 | +2.94 / +3.27 s |

In the experimental trace, initial rejections, repair attempts, and fallback refusals use all 60
requests per cell. All validation rejections use completed validations. “Repairs
accepted” means the second attempt passed adapter validation, including
valid model refusals. It measures adapter behavior. Independent scores
come from the evidence-based review above.

| Granite 3.3 | Initial rejections | All validation rejections | Repair attempts | Repairs accepted | Repaired answers / model refusals | Exhaustion refusals | Generation + judge calls | Mean judge time per response |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2B | 29/60 | 39/89 | 29/60 | 19/29 (65.5%) | 1 / 18 | 10/60 | 89 + 81 | 1.01 s |
| 8B | 21/60 | 42/81 | 21/60 | 0/21 (0.0%) | 0 / 0 | 21/60 | 81 + 49 | 1.68 s |

A plain-RAG cell uses 60 generation calls. An experimental cell also
runs evidence extraction and, when applicable, a support verdict.
Mean judge time is part of the recorded request latency.
Among the 8B cell's 21 exhaustion refusals, 19 had a missing quote on both
attempts. Eighteen of those 19 were answerable. This distinction matters
because those refusals came from the citation shape check rather than a
semantic verdict. Valid citation percentages are conditional on
non-refusals, so read them alongside the answerable refusal counts.

For PR #21, 6 of 60 requests on 2B and 2 of 60 on 8B triggered repair.
Each model repaired one supported answer and one model refusal. Four 2B
requests exhausted the budget. The two models used 70 and 62 answer
generations and 40 and 44 judge calls, respectively. The live pilot also
showed that the validator rejects an invented appeal timeline with a real
quote (8B, U015) but can accept a cited answer to a different policy question
(8B, A026).

- **Unsupported claims** fell from 4 to 0 responses for 2B and from 8 to 0 for 8B in both guarded arms. Both guarded arms correctly refused all 15 unanswerable questions per model in this run.
- **2B team Mellea** recovered 3 correct answers and cut 4 false refusals relative to the experimental arm. It answered 4 fewer questions correctly than plain RAG. Its mean request took 1.34 s, between plain RAG at 0.62 s and the experimental arm at 2.39 s.
- **8B team Mellea** recovered 18 correct answers and cut 19 false refusals relative to the experimental arm. It answered one more question correctly than plain RAG and removed the three unsupported answers on unanswerables. Its mean request took 3.82 s, between plain RAG at 2.51 s and the experimental arm at 5.45 s.
- **Citation relevance** received a separate grade. Team 2B echoed the ASL question (A022). Team 8B returned a true FIU enrollment condition without answering which grades qualify (A026). Both output quotes were exact, and both citations lost credit because they failed to support an answer to the question.

### Limitations

These results cover a single run on a fixed six-document FIU policy snapshot.
The unanswerable split contains 15 questions, so one label changes its rates
by 6.7 percentage points. The exact reference passage was retrieved for
44 of 45 answerable questions. The below-C rule for A026 was absent from both
pipelines' prompts, so answerable scores include retrieval failures.

The same local model generates and judges each candidate. Its judgments
can accept irrelevant evidence or reject a supported answer. The quote check
verifies that the quoted text occurs in the cited passage. The judge uses a
separately extracted span and the full passage, so acceptance does not prove
that the displayed quote supports the answer on its own. Exact matching can
penalize minor formatting differences, and the single-citation schema limits
synthesis across passages. The live acceptance probe and pilot test
specific failure modes. Pilot questions also occur in the 60-question set,
and the appeal-outcome failure examined during development corresponds to
U015. Treat the results as exploratory. A future optimization should be
recorded as a separate experiment and evaluated on unseen questions.

Plain RAG does not request a citation, so the citation rates measure the
two pipelines as configured. The run used a shared context and token cap,
while the prompt, format, and number of calls differed between arms.
Latency measures elapsed pipeline time from the saved runs, including judge
and repair calls and any model-load effects. There was no repeated timing
trial or counterbalanced run order. The PR #21 results apply to its pinned,
unmerged implementation.
