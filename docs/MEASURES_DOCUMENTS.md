# Measure: Documents

The "Documents" row of [PLAN_1.0.md](PLAN_1.0.md#how-we-measure): **27/30 correct answers with a verifiable
excerpt, plus 10 unanswerable cases**, on Italian documents with tables and same-name files.

## The eval set

`eval/documents/docs/` holds eight short invented documents of a fictional cooperative (no real people, companies or
places): Markdown with two tables, plain text, one CSV, and two files with the same name and different contents,
`2024/verbale.md` and `2025/verbale.md`. `eval/documents/cases.json` holds 40 cases:

- 30 answerable (`answer_any`: acceptable answers; `evidence`: the file and an exact substring the cited excerpt must
  contain): single facts, numbers, dates, table and CSV lookups, eight questions that name a year to pick one of the
  two `verbale.md`, three that need two documents (all their evidence must be cited);
- 10 unanswerable: the documents do not hold the answer.

`tests/test_documents_eval.py` checks the set (every substring is in its file, 30 + 10 cases, the same-name files)
and the scorer on canned answers, and runs the runner once through the API with the mock backend.

## Running it

```
python scripts/measure_documents.py --base http://NODE:8000 --token-file ~/.localmesh/token --out documents.json
```

The runner creates a throwaway project, uploads every file the way the web app does (one multipart request per file,
by its own name, so the two `verbale.md` collide as they would for a person), waits until the sources are indexed,
asks each question in a new project chat through `POST /api/run/stream`, and reads each answer's Context used rows
(`GET /api/sessions/{sid}/messages/{id}/context`). At the end it deletes the chats and the project, whose uploads go
with it, also on Ctrl-C, SIGTERM or an error. The token is read from the file and never printed. Options: `--only
a01,u03`, `--think deep`, `--timeout` (seconds per answer, default 600). Run it when the node is idle; 40 answers
keep the GPU busy for a while.

`--mock` runs against `localmesh serve --mock`: it checks the plumbing (upload, indexing, streaming, context,
cleanup) and exits 0 when no case errored; the canned answers make the scores meaningless.

## Scoring

- **Answerable**: passes when the answer holds one of `answer_any` (case and accents ignored, `145.000` = `145000`,
  short numbers as whole numbers) **and** for each evidence item it cites `[n]` an excerpt from that file (told by the
  uploaded file's sha256, so the other year's `verbale.md` does not count) that contains the substring (whitespace
  ignored). An excerpt the model was given but did not cite is reported ("given but not cited"), never counted.
- **Unanswerable**: passes when the answer declines ("non è indicato", "non risulta", "non trovo", "i documenti non
  ...", "nessuna informazione", and similar). A citation next to a decline is allowed.

The run prints a table and `answerable N/30, unanswerable M/10`, and writes the JSON report given by `--out` (answers,
cited files, retrieval diagnosis per case, totals). Exit code 0 means both thresholds were met on the full set.

## Results

| Date | Node and model | Answerable | Unanswerable | Notes |
|---|---|---|---|---|
| 2026-12-13 | GPU node, Qwen4 35B-A3B (llama.cpp) | 29/30 | 10/10 | ~5 s per answer. a29 (two documents, the CSV of suppliers) missed: the CSV excerpt was not retrieved, and the model said the documents do not name the supplier. u08 first scored as a miss because the runner did not know the phrasing "non è stato approvato alcun ... nei documenti disponibili"; the patterns now include it and the same answers rescore 10/10. |
