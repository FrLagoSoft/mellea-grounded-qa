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

### Typed answer with citation (#10)

```bash
python -m pip install -r requirements.txt
python -m pytest -q              # offline tests, no model needed
python -m grounded_qa.answer     # needs Ollama with granite4.1:3b
```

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

```bash
python -m pytest -q                # includes the offline grounding tests
python -m grounded_qa.grounding    # needs Ollama with granite4.1:3b
```

`grounding_requirement(question, passages, backend)` in `grounded_qa/grounding.py`
passes an answer only if both checks hold:

1. `citation_id` is a real passage ID and `quote` is copied word for word from
   that passage (plain Python, no model call).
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