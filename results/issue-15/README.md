# Issue #15 run artifacts

The two archived full runs contain manifests, frozen retrieval snapshots,
raw JSONL responses, evaluated review CSVs, and summaries. These files are
allowlisted in Git so reviewers can reproduce the reported metrics
offline. The raw JSONL preserves the measured outputs and timings. The
evaluated CSVs preserve the AI-assisted labels and review notes.

- `baseline/` holds the saved plain-RAG runs and reviewed scores.
- `experimental-grounded/` holds the full v4 run, validation traces,
  grades, and the combined `comparison.json`.

The evaluated CSVs preserve the 19 original `MANUAL REVIEW` markers in
`review_note`. The four revised rows also carry `reconsidered` and explain
the final label. The `preliminary` flag in `comparison.json` identifies
the exploratory comparison pending the official grounding implementation.
New runs, blank review CSVs, lock files, pilots, excluded adapter revisions,
logs, and local submission drafts are Git-ignored.

See the project [README](../../README.md) for reproduction commands.
