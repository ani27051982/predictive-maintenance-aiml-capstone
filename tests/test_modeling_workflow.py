"""End-to-end tests for the standalone preparation, training and evaluation CLIs.

The real registered dataset is prepared once per module. Training runs use a
reduced experiment plan (two folds, one tuned trial) so the workflow finishes
in seconds while still exercising every stage, including MLflow tracking.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from src import data_preparation, model_evaluation, model_training  # noqa: E402
from src.modeling_helpers import (  # noqa: E402
    ModelingError,
    read_json,
    sha256_file,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
PLAN = read_json(ROOT / "config" / "modeling_experiment_plan.json")
REQUIRED_MEMBERS = [
    "train.csv",
    "test.csv",
    "split_metadata.json",
    "dataset_schema.json",
    "data_preparation_config.json",
    "partition_lineage.csv",
]


@pytest.fixture(scope="module")
def workspace():
    """Temporary directory inside the repository (preparation requires it)."""
    parent = ROOT / "artifacts"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="_pytest_workflow_", dir=parent) as path:
        yield Path(path)


@pytest.fixture(scope="module")
def prepared(workspace):
    output = workspace / "prepared"
    exit_code = data_preparation.main(["--output-dir", str(output), "--json"])
    assert exit_code == 0
    return output


def reduced_plan(path, **overrides):
    plan = json.loads(json.dumps(PLAN))
    plan["baseline_model_ids"] = ["dummy_classifier"]
    plan["candidate_model_ids"] = ["decision_tree"]
    plan["approved_trials"] = {
        "decision_tree": PLAN["approved_trials"]["decision_tree"][:1]
    }
    plan["cv_folds"] = 2
    plan.update(overrides)
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def training_args(prepared_artifact, config, output, tracking):
    return argparse.Namespace(
        prepared_artifact=str(prepared_artifact),
        config=str(config),
        output_dir=str(output),
        tracking_uri=f"sqlite:///{tracking}",
        experiment_name="pytest-workflow",
    )


@pytest.fixture(scope="module")
def trained(prepared, workspace):
    config = reduced_plan(workspace / "plan.json")
    output = workspace / "trained"
    tracking = workspace / "mlflow.db"

    result = model_training.run_training(
        training_args(prepared, config, output, tracking)
    )
    return result, output, config, tracking


# ---------------------------------------------------------------------------
# Preparation CLI
# ---------------------------------------------------------------------------


def test_preparation_outputs_verified_partitions(prepared):
    train = pd.read_csv(prepared / "train.csv")
    test = pd.read_csv(prepared / "test.csv")
    manifest = read_json(prepared / "artifact_manifest.json")

    assert (len(train), len(test)) == (15628, 3907)
    assert list(train.columns) == PLAN["feature_columns"] + [PLAN["target_column"]]
    assert sha256_file(prepared / "train.csv") == PLAN["expected_training_sha256"]
    assert sha256_file(prepared / "test.csv") == PLAN["expected_holdout_sha256"]
    assert manifest["artifact_count"] == len(manifest["artifacts"]) == 10


def test_preparation_text_summary_and_idempotent_rerun(prepared, capsys):
    exit_code = data_preparation.main(["--output-dir", str(prepared)])

    output = capsys.readouterr().out.splitlines()
    assert exit_code == 0
    assert output[0] == "Preparation completed successfully."
    assert output[1:3] == ["Training rows: 15628", "Holdout rows: 3907"]
    assert output[3].startswith("Output: artifacts/_pytest_workflow_")


def test_preparation_reports_validation_failures(workspace, capsys):
    exit_code = data_preparation.main(
        ["--output-dir", "/tmp/outside-repository", "--json"]
    )

    failure = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert failure["status"] == "FAILED"
    assert failure["error_type"] == "ProjectConfigurationError"
    assert "inside repository" in failure["message"]
    assert data_preparation.main(["--dataset", "data/missing.csv"]) == 2


def test_preparation_reports_unexpected_failures(monkeypatch, capsys):
    def explode(**kwargs):
        raise RuntimeError("disk vanished")

    monkeypatch.setattr(data_preparation, "run_preparation", explode)

    assert data_preparation.main(["--json"]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "status": "FAILED",
        "error_type": "RuntimeError",
        "message": "disk vanished",
        "exit_code": 1,
    }
    assert data_preparation.main([]) == 1


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def test_training_selects_and_persists_a_model(trained):
    result, output, _, tracking = trained

    assert result["status"] == "COMPLETED"
    assert result["configurations_evaluated"] == 3
    assert result["cv_fits"] == 6
    assert result["selected_model"] == "decision_tree"
    assert result["holdout_used_for_selection"] is False
    assert 0.5 < result["selected_cv_macro_f1"] < 1

    metadata = read_json(output / "model_metadata.json")
    assert metadata["model_sha256"] == sha256_file(output / "best_model.joblib")
    assert metadata["model_sha256"] == result["model_sha256"]
    assert metadata["training_rows"] == 15628
    assert metadata["holdout_used_for_training"] is False
    assert metadata["feature_columns"] == PLAN["feature_columns"]

    experiments = read_json(output / "experiment_results.json")["configurations"]
    assert [e["configuration_source"] for e in experiments] == [
        "DEFAULT",
        "DEFAULT",
        "TUNED",
    ]
    folds = pd.read_csv(output / "fold_metrics.csv")
    assert set(folds["fold"]) == {1, 2}
    assert set(folds["partition"]) == {"train", "test"}
    assert read_json(output / "selected_configuration.json")["model_id"] == (
        "decision_tree"
    )

    model = joblib.load(output / "best_model.joblib")
    assert list(model.named_steps) == PLAN["pipeline_step_layouts"]["decision_tree"]

    mlflow.set_tracking_uri(f"sqlite:///{tracking}")
    client = MlflowClient()
    experiment = client.get_experiment_by_name("pytest-workflow")
    runs = client.search_runs([experiment.experiment_id])
    stages = {r.data.tags.get("experiment_stage") for r in runs}
    assert len(runs) == 4
    assert "FINAL_TRAINING" in stages
    assert all(r.data.tags["holdout_used"] == "false" for r in runs)


def test_training_from_archive_with_group_aware_folds(prepared, workspace):
    archive = workspace / "prepared.zip"
    manifest = {
        "artifacts": [
            {
                "relative_path": name,
                "sha256": sha256_file(prepared / name),
                "size_bytes": (prepared / name).stat().st_size,
            }
            for name in REQUIRED_MEMBERS
        ]
    }
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in REQUIRED_MEMBERS:
            bundle.write(prepared / name, name)
        bundle.writestr("artifact_manifest.json", json.dumps(manifest))

    config = reduced_plan(
        workspace / "group_plan.json",
        group_aware_cv_required=True,
        approved_trials={"decision_tree": []},
    )
    output = workspace / "trained_from_archive"

    result = model_training.run_training(
        training_args(archive, config, output, workspace / "group.db")
    )

    assert result["configurations_evaluated"] == 2
    assert (output / "prepared_input" / "train.csv").is_file()
    assert (output / "best_model.joblib").is_file()


def _training_failure(workspace, name, **plan_overrides):
    return reduced_plan(workspace / f"{name}.json", **plan_overrides)


def test_training_rejects_non_empty_output(trained, prepared):
    _, output, config, tracking = trained

    with pytest.raises(ModelingError, match="output directory must be empty"):
        model_training.run_training(training_args(prepared, config, output, tracking))


def test_training_rejects_lineage_mismatch(prepared, workspace):
    copy = workspace / "short_lineage"
    shutil.copytree(prepared, copy)
    lineage = pd.read_csv(copy / "partition_lineage.csv")
    trimmed = lineage.drop(lineage.index[lineage["Partition"].eq("TRAIN")][:1])
    trimmed.to_csv(copy / "partition_lineage.csv", index=False)
    manifest = read_json(copy / "artifact_manifest.json")
    for entry in manifest["artifacts"]:
        if entry["relative_path"] == "partition_lineage.csv":
            entry["sha256"] = sha256_file(copy / "partition_lineage.csv")
            entry["size_bytes"] = (copy / "partition_lineage.csv").stat().st_size
    write_json(manifest, copy / "artifact_manifest.json")
    config = _training_failure(workspace, "group_only", group_aware_cv_required=True)

    with pytest.raises(ModelingError, match="lineage row count mismatch"):
        model_training.run_training(
            training_args(copy, config, workspace / "lineage_out", workspace / "l.db")
        )


def test_training_rejects_entirely_missing_feature(prepared, workspace, monkeypatch):
    real_load = model_training.load_partition

    def load_without_rpm(*args):
        features, target = real_load(*args)
        return features.assign(Engine_RPM=float("nan")), target

    monkeypatch.setattr(model_training, "load_partition", load_without_rpm)
    config = _training_failure(workspace, "nan_feature")

    with pytest.raises(ModelingError, match="Entirely missing training feature"):
        model_training.run_training(
            training_args(prepared, config, workspace / "nan_out", workspace / "n.db")
        )


def test_training_rejects_unmapped_candidates(prepared, workspace, monkeypatch):
    class MissingOnLookup(dict):
        """Fingerprints present while logging, absent when ranking."""

        def __getitem__(self, key):
            return "logged"

        def get(self, key, default=None):
            return None

    config = _training_failure(
        workspace, "unmapped", approved_trials={"decision_tree": []}
    )
    real_read_json = model_training.read_json

    def read_with_unmapped(path):
        data = real_read_json(path)
        data["configuration_ids"] = MissingOnLookup()
        return data

    monkeypatch.setattr(model_training, "read_json", read_with_unmapped)

    with pytest.raises(ModelingError, match="Missing verified configuration"):
        model_training.run_training(
            training_args(prepared, config, workspace / "um_out", workspace / "u.db")
        )


def test_training_cli(prepared, workspace, monkeypatch, capsys):
    config = reduced_plan(
        workspace / "cli_plan.json", approved_trials={"decision_tree": []}
    )
    argv = [
        "model_training",
        "--prepared-artifact",
        str(prepared),
        "--config",
        str(config),
        "--output-dir",
        str(workspace / "cli_out"),
        "--tracking-uri",
        f"sqlite:///{workspace / 'cli.db'}",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    assert model_training.main() == 0
    stdout = capsys.readouterr().out
    progress, _, summary = stdout.partition("{")
    assert progress.splitlines() == [
        "Completed configuration: dummy_classifier-default",
        "Completed configuration: decision_tree-default",
    ]
    assert json.loads("{" + summary)["status"] == "COMPLETED"

    assert model_training.main() == 1  # output directory is no longer empty
    failure = capsys.readouterr().err.splitlines()[0]
    assert json.loads(failure) == {
        "status": "FAILED",
        "error": "Training output directory must be empty.",
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluation_args(prepared, model_dir, config, output, tracking):
    return argparse.Namespace(
        prepared_artifact=str(prepared),
        model_dir=str(model_dir),
        config=str(config),
        output_dir=str(output),
        tracking_uri=f"sqlite:///{tracking}",
        experiment_name="pytest-evaluation",
    )


def test_evaluate_standalone_trained_model(trained, prepared, workspace):
    _, model_dir, config, _ = trained
    output = workspace / "evaluation"

    result = model_evaluation.run_evaluation(
        evaluation_args(prepared, model_dir, config, output, workspace / "e.db")
    )

    assert result["status"] == "COMPLETED"
    assert result["holdout_rows"] == 3907
    assert result["model_refitted"] is False
    assert result["model_sha256"] == sha256_file(model_dir / "best_model.joblib")
    assert sum(map(sum, result["confusion_matrix"])) == 3907
    predictions = pd.read_csv(output / "holdout_predictions.csv")
    assert len(predictions) == 3907
    assert predictions["Faulty_Class_Probability"].between(0, 1).all()
    report = read_json(output / "classification_report.json")
    assert {"Normal", "Faulty", "accuracy"} <= set(report)
    assert read_json(output / "evaluation_metadata.json") == result


def test_evaluate_committed_notebook_model(prepared, workspace):
    output = workspace / "notebook_evaluation"
    before = sha256_file(ROOT / "models" / "best_model.joblib")

    result = model_evaluation.run_evaluation(
        evaluation_args(
            prepared,
            ROOT / "models",
            ROOT / "config" / "modeling_experiment_plan.json",
            output,
            workspace / "nb.db",
        )
    )

    notebook_metadata = read_json(ROOT / "models" / "model_metadata.json")
    assert result["model_sha256"] == notebook_metadata["model_artifact"]["sha256"]
    assert result["model_id"] == notebook_metadata["model_id"]
    assert sha256_file(ROOT / "models" / "best_model.joblib") == before


def _model_copy(model_dir, workspace, name, **metadata_overrides):
    copy = workspace / name
    shutil.copytree(model_dir, copy, ignore=shutil.ignore_patterns("prepared_input"))
    metadata = read_json(copy / "model_metadata.json")
    metadata.update(metadata_overrides)
    write_json(metadata, copy / "model_metadata.json")
    return copy


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"feature_columns": ["Engine_RPM"]}, "feature contract mismatch"),
        ({"classification_threshold": 0.4}, "Frozen threshold mismatch"),
    ],
)
def test_evaluation_rejects_contract_changes(
    trained, prepared, workspace, overrides, match
):
    _, model_dir, config, _ = trained
    name = "model_" + "_".join(overrides)
    copy = _model_copy(model_dir, workspace, name, **overrides)

    with pytest.raises(ModelingError, match=match):
        model_evaluation.run_evaluation(
            evaluation_args(
                prepared, copy, config, workspace / f"{name}_out", workspace / "x.db"
            )
        )


def test_evaluation_detects_model_changes(trained, prepared, workspace, monkeypatch):
    _, model_dir, config, _ = trained
    real_sha = model_evaluation.sha256_file

    monkeypatch.setattr(model_evaluation, "sha256_file", lambda path: "0" * 64)

    with pytest.raises(ModelingError, match="changed during evaluation"):
        model_evaluation.run_evaluation(
            evaluation_args(
                prepared, model_dir, config, workspace / "changed", workspace / "c.db"
            )
        )
    assert real_sha(model_dir / "best_model.joblib")


def test_evaluation_cli(trained, prepared, workspace, monkeypatch, capsys):
    _, model_dir, config, _ = trained
    output = workspace / "cli_evaluation"
    argv = [
        "model_evaluation",
        "--prepared-artifact",
        str(prepared),
        "--model-dir",
        str(model_dir),
        "--config",
        str(config),
        "--output-dir",
        str(output),
        "--tracking-uri",
        f"sqlite:///{workspace / 'cli_eval.db'}",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    assert model_evaluation.main() == 0
    assert json.loads(capsys.readouterr().out)["holdout_rows"] == 3907

    assert model_evaluation.main() == 1
    failure = json.loads(capsys.readouterr().err.splitlines()[0])
    assert failure == {
        "status": "FAILED",
        "error": "Evaluation output directory must be empty.",
    }
