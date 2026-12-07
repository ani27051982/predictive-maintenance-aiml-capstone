"""Centralized environment-independent project configuration."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class ProjectConfigurationError(RuntimeError):
    """Raised when project configuration is invalid."""


# --------------------------------------------------------------------------
# Environment-independent project root
# --------------------------------------------------------------------------

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROJECT_ROOT = Path(
    os.environ.get(
        "PREDICTIVE_MAINTENANCE_ROOT",
        str(DEFAULT_PROJECT_ROOT)
    )
).expanduser().resolve()

CONFIG_PATH = PROJECT_ROOT / "config" / "portable_config.json"


def load_project_config(
    config_path: Path | None = None
) -> dict[str, Any]:
    """Load and validate the portable configuration document."""

    path = Path(config_path or CONFIG_PATH)

    if not path.is_file():
        raise ProjectConfigurationError(
            f"Configuration file not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)

    except (OSError, json.JSONDecodeError) as error:
        raise ProjectConfigurationError(
            f"Unable to load configuration: {error}"
        ) from error

    if not isinstance(config, dict):
        raise ProjectConfigurationError(
            "Configuration must be a JSON object."
        )

    required_sections = {
        "project",
        "paths",
        "dataset",
        "machine_learning",
        "validation",
        "logging",
        "security"
    }

    missing_sections = required_sections - set(config)

    if missing_sections:
        raise ProjectConfigurationError(
            f"Missing configuration sections: "
            f"{sorted(missing_sections)}"
        )

    return config


def resolve_project_path(relative_path: str | Path) -> Path:
    """Resolve a relative path safely inside the project root."""

    candidate = Path(relative_path)

    if candidate.is_absolute() or ".." in candidate.parts:
        raise ProjectConfigurationError(
            f"Invalid relative project path: {relative_path}"
        )

    resolved = (PROJECT_ROOT / candidate).resolve()

    if not resolved.is_relative_to(PROJECT_ROOT):
        raise ProjectConfigurationError(
            f"Path escapes project root: {relative_path}"
        )

    return resolved


# --------------------------------------------------------------------------
# Load centralized configuration
# --------------------------------------------------------------------------

PROJECT_CONFIG = load_project_config()

PROJECT_METADATA = PROJECT_CONFIG["project"]

PROJECT_NAME = PROJECT_METADATA["name"]
PROJECT_VERSION = PROJECT_METADATA["version"]
PROJECT_AUTHOR = PROJECT_METADATA["author"]

DATASET_CONFIG = PROJECT_CONFIG["dataset"]

ML_CONFIG = PROJECT_CONFIG["machine_learning"]

VALIDATION_CONFIG = PROJECT_CONFIG["validation"]

LOGGING_CONFIG = PROJECT_CONFIG["logging"]

SECURITY_CONFIG = PROJECT_CONFIG["security"]


# --------------------------------------------------------------------------
# Directory and file registries
# --------------------------------------------------------------------------

PROJECT_DIRECTORIES = {
    key: resolve_project_path(path)
    for key, path in
    PROJECT_CONFIG["paths"]["directories"].items()
}

PROJECT_FILES = {
    key: resolve_project_path(path)
    for key, path in
    PROJECT_CONFIG["paths"]["files"].items()
}

DATA_DIR = PROJECT_DIRECTORIES["data"]
SRC_DIR = PROJECT_DIRECTORIES["src"]
CONFIG_DIR = PROJECT_DIRECTORIES["config"]
ARTIFACTS_DIR = PROJECT_DIRECTORIES["artifacts"]
VALIDATION_DIR = PROJECT_DIRECTORIES["validation_artifacts"]
MODELS_DIR = PROJECT_DIRECTORIES["models"]
LOGS_DIR = PROJECT_DIRECTORIES["logs"]
REPORTS_DIR = PROJECT_DIRECTORIES["reports"]
FIGURES_DIR = PROJECT_DIRECTORIES["report_figures"]

RAW_DATA_PATH = PROJECT_FILES["raw_dataset"]
CLEANED_DATA_PATH = PROJECT_FILES["cleaned_dataset"]
TRAIN_DATA_PATH = PROJECT_FILES["train_dataset"]
TEST_DATA_PATH = PROJECT_FILES["test_dataset"]
BEST_MODEL_PATH = PROJECT_FILES["best_model"]


# --------------------------------------------------------------------------
# Dataset schema
# --------------------------------------------------------------------------

DATASET_FILENAME = DATASET_CONFIG["filename"]

FEATURE_COLUMNS = list(
    DATASET_CONFIG["feature_columns"]
)

EXPECTED_COLUMNS = list(
    DATASET_CONFIG["expected_columns"]
)

TARGET_COLUMN = DATASET_CONFIG["target_column"]

VALID_TARGET_VALUES = list(
    DATASET_CONFIG["valid_target_values"]
)

TARGET_LABEL_MAPPING = {
    int(key): value
    for key, value
    in DATASET_CONFIG["target_label_mapping"].items()
}

COLUMN_ALIASES = DATASET_CONFIG["column_aliases"]

POSITIVE_CLASS = int(
    DATASET_CONFIG["positive_class"]
)

NEGATIVE_CLASS = int(
    DATASET_CONFIG["negative_class"]
)

EXPECTED_FEATURE_COUNT = len(FEATURE_COLUMNS)

EXPECTED_COLUMN_COUNT = len(EXPECTED_COLUMNS)

REGISTERED_DATASET_CHECKSUM = DATASET_CONFIG[
    "registered_sha256"
]


# --------------------------------------------------------------------------
# Machine learning configuration
# --------------------------------------------------------------------------

RANDOM_SEED = int(ML_CONFIG["random_seed"])

TEST_SIZE = float(ML_CONFIG["test_size"])

TRAIN_SIZE = 1.0 - TEST_SIZE

CV_FOLDS = int(ML_CONFIG["cv_folds"])

PRIMARY_SCORING = ML_CONFIG["primary_scoring"]

CLASSIFICATION_THRESHOLD = float(
    ML_CONFIG["classification_threshold"]
)


def validate_configuration() -> bool:
    """Verify essential project configuration invariants."""

    checks = {
        "Unique expected columns":
            len(EXPECTED_COLUMNS) == len(set(EXPECTED_COLUMNS)),

        "Unique feature columns":
            len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)),

        "Target excluded from features":
            TARGET_COLUMN not in FEATURE_COLUMNS,

        "Expected schema consistent":
            EXPECTED_COLUMNS == FEATURE_COLUMNS + [TARGET_COLUMN],

        "Binary target values":
            set(VALID_TARGET_VALUES) == {0, 1},

        "Positive and negative classes valid":
            {POSITIVE_CLASS, NEGATIVE_CLASS} == {0, 1},

        "Target mapping complete":
            set(TARGET_LABEL_MAPPING) == {0, 1},

        "Column aliases complete":
            set(COLUMN_ALIASES) == set(EXPECTED_COLUMNS),

        "Valid test fraction":
            0 < TEST_SIZE < 1,

        "Valid cross-validation folds":
            CV_FOLDS >= 2,

        "Valid classification threshold":
            0 < CLASSIFICATION_THRESHOLD < 1,

        "Valid dataset checksum":
            isinstance(REGISTERED_DATASET_CHECKSUM, str)
            and len(REGISTERED_DATASET_CHECKSUM) == 64
            and all(
                character in "0123456789abcdef"
                for character in REGISTERED_DATASET_CHECKSUM.lower()
            )
    }

    failed_checks = [
        name for name, passed in checks.items()
        if not passed
    ]

    if failed_checks:
        raise ProjectConfigurationError(
            "Configuration validation failed: "
            + ", ".join(failed_checks)
        )

    return True


CONFIGURATION_READY = validate_configuration()
