"""In-process tests for the registration command-line interface."""

import json
import logging
import runpy
import sys

import pytest

from src import data_registration as registration
from src.config import RAW_DATA_PATH
from src.utils import DatasetValidationError, ProjectFileError


def test_text_summary(synthetic_csv, isolated_workspace, capsys):
    exit_code = registration.main(
        [
            "--dataset",
            str(synthetic_csv),
            "--output-dir",
            str(isolated_workspace["output"]),
            "--skip-checksum",
        ]
    )

    lines = capsys.readouterr().out.splitlines()
    assert exit_code == registration.EXIT_SUCCESS
    assert "PREDICTIVE MAINTENANCE DATA REGISTRATION" in lines
    assert "Dataset: synthetic_engine_data.csv" in lines
    assert "Observations: 8" in lines
    assert "Numerical Features: 6" in lines
    assert "Class 0 (Normal): 4" in lines
    assert "Class 1 (Faulty): 4" in lines
    assert "Class Imbalance Ratio: 1.00:1" in lines
    assert "Warnings: 1" in lines  # checksum verification was skipped
    assert lines[-1] == "=" * 70


def test_registered_dataset_passes_checksum(isolated_workspace, capsys):
    exit_code = registration.main(
        [
            "--dataset",
            str(RAW_DATA_PATH),
            "--output-dir",
            str(isolated_workspace["output"]),
            "--json",
        ]
    )

    summary = json.loads(capsys.readouterr().out)
    assert exit_code == registration.EXIT_SUCCESS
    assert summary["total_observations"] == 19535
    assert summary["registration_successful"] is True
    checks = (isolated_workspace["output"] / "validation_checks.csv").read_text()
    assert "Registered dataset checksum,PASSED" in checks


def test_unexpected_failures_return_execution_failure(monkeypatch, caplog):
    def explode(**kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(registration, "register_dataset", explode)

    with caplog.at_level(logging.ERROR):
        assert registration.main([]) == registration.EXIT_EXECUTION_FAILURE

    assert "Unexpected dataset registration failure." in caplog.text


def test_output_may_not_overwrite_the_dataset(valid_dataset, isolated_workspace):
    output = isolated_workspace["output"]
    output.mkdir(parents=True)
    dataset = output / "dataset_overview.csv"
    valid_dataset.to_csv(dataset, index=False)

    with pytest.raises(ProjectFileError, match="overwrite the input dataset"):
        registration.register_dataset(
            dataset_path=dataset,
            output_dir=output,
            verify_registered_checksum=False,
        )


def test_failure_evidence_errors_are_logged(
    valid_dataset, isolated_workspace, monkeypatch, caplog
):
    dataset = isolated_workspace["dataset"]
    valid_dataset.assign(Engine_Condition=0).to_csv(dataset, index=False)

    def failing_save(*args, **kwargs):
        raise OSError("read-only volume")

    monkeypatch.setattr(registration, "save_json_artifact", failing_save)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(DatasetValidationError):
            registration.register_dataset(
                dataset_path=dataset,
                output_dir=isolated_workspace["output"],
                verify_registered_checksum=False,
            )

    assert "Unable to persist failure evidence: read-only volume" in caplog.text
    assert not (isolated_workspace["output"] / "artifact_manifest.json").exists()


@pytest.mark.parametrize(
    "module",
    [
        "src.data_registration",
        "src.data_preparation",
        "src.model_training",
        "src.model_evaluation",
    ],
)
def test_module_entry_points_exit_with_status(module, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [module, "--version" if "regis" in module else "-h"])

    with pytest.raises(SystemExit) as raised:
        runpy.run_module(module, run_name="__main__", alter_sys=True)

    assert raised.value.code == 0
    output = capsys.readouterr().out
    assert output.strip()
