import json

import pytest

from chronicler.evaluation.replay import recompute
from chronicler.evaluation.tracking import export_run, flatten_metrics, track_replay


def test_replay_metrics_have_stable_mlflow_names():
    metrics = flatten_metrics(recompute())
    assert metrics["retrieval_vector_recall_at_5"] == pytest.approx(0.647436)
    assert metrics["sensitivity_vector_n"] == 21.0
    assert metrics["provocations_passed"] == 10.0


def test_track_replay_logs_run_and_artifacts(tmp_path):
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    run_id = track_replay(recompute(), tracking_uri=uri, run_name="pytest-replay")
    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)

    assert run.info.run_name == "pytest-replay"
    assert run.data.params["source_commit"] == "8c3e578"
    assert run.data.metrics["retrieval_vector_recall_at_10"] == pytest.approx(0.75)
    assert run.data.tags["chronicler.kind"] == "offline_replay"
    assert {"results", "data"} <= {item.path for item in client.list_artifacts(run_id)}


def test_export_run_is_portable(tmp_path):
    pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    run_id = track_replay(recompute(), tracking_uri=uri, run_name="portable")
    destination = tmp_path / "record.json"
    export_run(run_id, destination, tracking_uri=uri)

    text = destination.read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["run_id"] == run_id
    assert record["params"]["answerable_questions"] == "26"
    assert record["metrics"]["provocations_passed"] == 10.0
    assert "results/benchmark.json" in record["artifacts"]
    assert str(tmp_path) not in text
