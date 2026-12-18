# Tracked replay snapshot

[`replay_run.json`](replay_run.json) is a portable export of one real MLflow run logged on
2026-12-18 with MLflow 3.18.2:

- experiment `the-chronicler-eval`, run `offline-replay-2026-12-18`,
  run ID `eded383b2baf4b998e01ab04a124a58a`;
- 102 flattened metrics, 8 parameters and 16 artifacts;
- source: the frozen benchmark from 2026-10-10, recomputed offline. No LLM or embedding
  calls were made.

The command was:

```bash
chronicler eval replay --track --run-name offline-replay-2026-12-18 \
  --export results/mlflow/replay_run.json
```

The local MLflow backend was `mlruns/chronicler.db` (SQLite, ignored by git). MLflow stores
absolute artifact URIs in that backend, so it is not portable and is not committed; the
JSON snapshot is. To recreate the store and view it, run from the repository root:

```bash
pip install -e ".[tracking]"
chronicler eval replay --track --run-name reproduce-replay
mlflow ui --backend-store-uri sqlite:///mlruns/chronicler.db
```

The run has the full retrieval, sensitivity, generation and provocation metrics from
`results/benchmark.json`, the source and benchmark hashes, and the benchmark inputs,
result records, comparison report and figures as artifacts. The backend-store export is a
snapshot, not a replacement for the frozen results or for `results/manifest.json`.
