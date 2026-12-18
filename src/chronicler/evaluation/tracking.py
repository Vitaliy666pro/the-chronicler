"""Optional MLflow tracking for the frozen benchmark replay.

The public repository keeps a portable JSON record of the run. The local MLflow
backend is a SQLite database under ``mlruns/``; it is ignored because its artifact
locations are machine-specific. ``chronicler eval replay --track`` recreates it.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any

from chronicler.config import PROJECT_ROOT
from chronicler.evaluation.replay import RESULTS_DIR

EXPERIMENT_NAME = "the-chronicler-eval"
DEFAULT_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlruns' / 'chronicler.db').as_posix()}"
ARTIFACTS = (
    "results/benchmark.json",
    "results/manifest.json",
    "results/comparison.md",
    "results/README.md",
    "results/retrieval/vector.csv",
    "results/retrieval/hybrid.csv",
    "results/retrieval/fts.csv",
    "results/generation/deepseek-flash-high.jsonl",
    "results/generation/deepseek-flash-high-rerun.jsonl",
    "results/generation/deepseek-v4-pro-high.jsonl",
    "results/generation/deepseek-v4-pro-low.jsonl",
    "results/provocations.jsonl",
    "results/figures/retrieval_metrics.png",
    "results/figures/cost_latency.png",
    "data/eval/chronicler_questions.csv",
    "data/eval/chronicler_provocations.csv",
)


def _slug(text: str) -> str:
    """A metric name MLflow accepts, built from a benchmark key."""
    text = text.lower().replace("@", "_at_")
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", text)).strip("_")


def flatten_metrics(values: dict[str, Any]) -> dict[str, float]:
    """Turn nested benchmark results into flat MLflow metric names."""
    metrics: dict[str, float] = {}

    def add(prefix: str, scores: dict[str, Any]) -> None:
        for name, value in scores.items():
            if isinstance(value, (int, float)):
                metrics[f"{prefix}_{_slug(name)}"] = float(value)

    for mode, scores in values["retrieval"].items():
        add(f"retrieval_{mode}", scores)
    for mode, scores in values["retrieval_sensitivity"]["mode"].items():
        add(f"sensitivity_{mode}", scores)
    for key, scores in values["generation"].items():
        add(f"generation_{_slug(key)}", scores)
    add("provocations", values["provocations"])
    return metrics


def _manifest() -> dict[str, Any]:
    return json.loads((RESULTS_DIR / "manifest.json").read_text(encoding="utf-8"))


def _parameters(values: dict[str, Any]) -> dict[str, str]:
    """Run metadata that is not a metric and contains no local paths."""
    manifest = _manifest()
    questions = manifest["files"]["data/eval/chronicler_questions.csv"]
    benchmark = manifest["files"]["results/benchmark.json"]
    excluded = values["retrieval_sensitivity"]["excluded_questions"]
    return {
        "benchmark_date": str(manifest["benchmark_date"]),
        "source_commit": str(manifest["source_commit"]),
        "source_repository": str(manifest["source_repository"]),
        "question_set_sha256": str(questions),
        "benchmark_sha256": str(benchmark),
        "question_count": str(values["generation"]["flash-high-d20"]["n"]),
        "answerable_questions": str(values["retrieval"]["vector"]["n"]),
        "sensitivity_excluded_questions": ",".join(excluded),
    }


def _log_artifacts(mlflow: Any) -> None:
    for relative in ARTIFACTS:
        path = PROJECT_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        mlflow.log_artifact(str(path), artifact_path=str(Path(relative).parent))


def default_tracking_uri() -> str:
    """MLFLOW_TRACKING_URI if set, otherwise a local SQLite file."""
    return os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI


def track_replay(values: dict[str, Any], *, tracking_uri: str | None = None,
                 experiment: str = EXPERIMENT_NAME, run_name: str | None = None) -> str:
    """Log one offline replay as a single MLflow run and return its run id."""
    try:
        import mlflow
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "MLflow is not installed: pip install -e '.[tracking]' "
            "or use the dev extra"
        ) from error
    uri = tracking_uri or default_tracking_uri()
    if uri.startswith("sqlite:///"):
        Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    selected_name = run_name or f"offline-replay-{dt.datetime.now(dt.timezone.utc).date()}"
    with mlflow.start_run(run_name=selected_name) as run:
        mlflow.set_tags({
            "chronicler.pipeline": "evaluation.replay",
            "chronicler.kind": "offline_replay",
            "chronicler.benchmark_date": str(_manifest()["benchmark_date"]),
        })
        mlflow.log_params(_parameters(values))
        mlflow.log_metrics(flatten_metrics(values))
        _log_artifacts(mlflow)
        return str(run.info.run_id)


def _artifact_paths(client: Any, run_id: str, prefix: str = "") -> list[str]:
    """All artifact paths of a run, without machine-specific absolute prefixes."""
    found: list[str] = []
    for item in client.list_artifacts(run_id, prefix):
        if item.is_dir:
            found.extend(_artifact_paths(client, run_id, item.path))
        else:
            found.append(item.path)
    return found


def export_run(run_id: str, destination: Path, *,
               tracking_uri: str | None = None) -> dict[str, Any]:
    """Write a portable JSON snapshot of a tracked run and return it."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri or default_tracking_uri())
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    tags = {key: value for key, value in run.data.tags.items()
            if key.startswith("chronicler.")}
    record = {
        "experiment": experiment.name,
        "run_id": run.info.run_id,
        "run_name": run.info.run_name,
        "created_at": dt.datetime.fromtimestamp(
            run.info.start_time / 1000, tz=dt.timezone.utc).isoformat(),
        "tags": tags,
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
        "artifacts": sorted(_artifact_paths(client, run_id)),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
