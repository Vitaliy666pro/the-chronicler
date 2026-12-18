# Saved benchmark

These are the frozen inputs behind the numbers in the root README. The benchmark was
run on 2026-10-10. All generated answer prose, citation excerpts and tool SQL were
removed when the files were made public; the remaining fields are enough to recompute
the reported metrics.

## Files

| path | contents |
|---|---|
| `retrieval/vector.csv`, `retrieval/hybrid.csv`, `retrieval/fts.csv` | top-10 chunk ids for each of 30 control questions, plus the scores written by the original run |
| `generation/deepseek-flash-high.jsonl` | 30 records from the original prompt, `deepseek-flash`, effort `high` |
| `generation/deepseek-v4-pro-high.jsonl` | same question set and prompt, `deepseek-v4-pro`, effort `high` |
| `generation/deepseek-v4-pro-low.jsonl` | same question set and prompt, `deepseek-v4-pro`, effort `low` |
| `generation/deepseek-flash-high-rerun.jsonl` | 30 records from a rerun of Flash High after the prompt edits from the adversarial review |
| `provocations.jsonl` | stored machine-check booleans for the 10 adversarial prompts |
| `benchmark.json` | derived tables, written by `python -m chronicler.evaluation.report` |
| `manifest.json` | SHA-256 of every public result/data file and of the upstream artifacts used |
| `comparison.md` | old-vs-new validation on the frozen artifacts |
| `figures/retrieval_metrics.png`, `figures/cost_latency.png` | README plots built only from these files |
| `mlflow/replay_run.json` | portable export of the tracked offline replay (run ID, metrics, parameters, artifacts) |
| `mlflow/README.md` | what the MLflow snapshot contains and how to recreate the local backend |

The question set is [`../data/eval/chronicler_questions.csv`](../data/eval/chronicler_questions.csv).
The adversarial prompts are [`../data/eval/chronicler_provocations.csv`](../data/eval/chronicler_provocations.csv).

## Metric definitions

- **Recall@K** — mean over answerable questions of the share of expected answer groups
  with at least one chunk in the top K. Alternative chunk ids (`a|b`) are one group.
- **Hit@K** — share of answerable questions with at least one expected chunk in the top K.
- **MRR** — mean reciprocal rank of the first expected chunk; zero when no top-10 hit matches.
- **found_expected** — `cited_chunk_ids` intersects the question's expected chunk ids.
  This is source coverage, not factual accuracy: the check is at question level and does
  not prove that a citation supports every sentence.
- **expected_group_coverage** — mean over answerable questions of the share of expected
  answer groups with at least one cited chunk. This is a finer-grained version of
  `found_expected`, not factual accuracy.
- **mean_chunk_citations** — mean number of distinct chunk ids cited per answer over all
  30 records; dataset-row citations are excluded. More citations are not automatically
  better.
- **correct_refusal** — for a question labelled `no_answer`, true only when `verdict` is
  `partial` or `not_found`. An absent verdict is not a refusal.
- **unverified_citations** — counts produced by the earlier parser: ids absent from the
  sources shown in the request. The current parser also drops malformed citation brackets;
  the archived answer prose was redacted, so those saved counts cannot be rechecked.
- **retrieval_sensitivity** — metrics after excluding q02, q05, q14, q23 and q26, the five
  questions whose expected labels were expanded after looking at vector-search hits.

The answered/refused counts for the four no-answer questions include known label issues:
q28 (Cook's population estimate) and q30 (a number in an editor's note) have an answer in
the dataset or apparatus although the original control-question labels mark them
`no_answer`. They are kept unchanged
so the archived numbers stay comparable; read the refusal column with that in mind.

## Prompt versions and fair comparison

The three `*-d20` runs share the same original prompt, question set and model settings.
They are the only three-way comparison in this repository. The `flash-high-d22` run is a
rerun after a small prompt edit (declined requests must not be marked `answered`, and the
Russian word for the board was fixed). The Pro runs were not repeated, so the rerun is
reported separately and is not mixed into the three-model table.

The reporting numbers from these records are in the root README. Sentence-level or manual
factual accuracy was not measured, and no claim-level entailment judge was run.

## Recompute

From the repository root, with no API key and no network:

```bash
chronicler eval replay
# or
python -m chronicler.evaluation.replay
```

The replay code re-derives `found_expected` and `correct_refusal` from the cited ids and
verdict, and checks that the saved flags disagree in zero records. It also computes
expected-group coverage, mean chunk citations and the pre-pooling sensitivity row. It
reproduces the figures with `python -m chronicler.evaluation.report` (matplotlib is a dev
dependency).

`chronicler eval replay --track` optionally logs the same recomputation as one MLflow
run. The committed portable snapshot is in [`mlflow/replay_run.json`](mlflow/replay_run.json);
[`mlflow/README.md`](mlflow/README.md) explains the local SQLite backend and how to open the
MLflow UI. The snapshot is not an extra LLM run and changes no benchmark number.
