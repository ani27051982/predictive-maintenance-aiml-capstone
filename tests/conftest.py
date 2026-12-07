"""Centralized reusable fixtures for automated validation tests."""

import os
import subprocess
import sys
import tempfile

from pathlib import Path

import pandas as pd
import pytest

from src.config import (
    PROJECT_ROOT,
    VALIDATION_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN
)


@pytest.fixture
def valid_dataset():
    """Return a fresh canonical synthetic dataset."""

    return pd.DataFrame({
        "Engine_RPM": [
            1200, 1500, 1800, 2100,
            1300, 1600, 1900, 2200
        ],
        "Lub_Oil_Pressure": [
            3.1, 3.5, 4.2, 4.8,
            3.2, 3.7, 4.3, 4.9
        ],
        "Fuel_Pressure": [
            8.1, 8.5, 9.1, 9.8,
            8.2, 8.7, 9.3, 9.9
        ],
        "Coolant_Pressure": [
            2.1, 2.5, 2.9, 3.2,
            2.2, 2.6, 3.0, 3.3
        ],
        "Lub_Oil_Temperature": [
            70, 75, 80, 85,
            72, 77, 82, 87
        ],
        "Coolant_Temperature": [
            75, 80, 85, 90,
            77, 82, 87, 92
        ],
        "Engine_Condition": [
            0, 0, 1, 1,
            0, 0, 1, 1
        ]
    })


@pytest.fixture
def original_header_dataset(valid_dataset):
    """Return synthetic data using original CSV headers."""

    return valid_dataset.rename(columns={
        "Engine_RPM": "Engine rpm",
        "Lub_Oil_Pressure": "Lub oil pressure",
        "Fuel_Pressure": "Fuel pressure",
        "Coolant_Pressure": "Coolant pressure",
        "Lub_Oil_Temperature": "lub oil temp",
        "Coolant_Temperature": "Coolant temp",
        "Engine_Condition": "Engine Condition"
    })


@pytest.fixture
def isolated_workspace():
    """Create an automatically cleaned test workspace."""

    parent = VALIDATION_DIR / "_pytest_sandbox"

    parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with tempfile.TemporaryDirectory(
        prefix="case_",
        dir=parent
    ) as temporary_directory:

        root = Path(temporary_directory)

        yield {
            "root": root,
            "dataset": root / "synthetic_engine_data.csv",
            "output": root / "registration_output"
        }


@pytest.fixture
def synthetic_csv(
    valid_dataset,
    isolated_workspace
):
    """Persist a valid synthetic dataset for integration tests."""

    path = isolated_workspace["dataset"]

    valid_dataset.to_csv(
        path,
        index=False
    )

    return path


@pytest.fixture
def cli_runner():
    """Execute registration CLI in a fresh Python process."""

    def run(*arguments):

        environment = os.environ.copy()

        environment.pop(
            "PYTHONPATH", None
        )

        environment.pop(
            "PREDICTIVE_MAINTENANCE_ROOT", None
        )

        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONUTF8"] = "1"

        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "src.data_registration",
                *map(str, arguments)
            ],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False
        )

    return run
