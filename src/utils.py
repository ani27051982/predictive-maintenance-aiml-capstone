"""Reusable utilities for the Predictive Maintenance project.

This module has no dependency on Google Colab or Google Drive.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import logging
import os
import re
import shutil
import tempfile
import time

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from .config import (
    PROJECT_ROOT,
    DATASET_CONFIG,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    VALID_TARGET_VALUES,
    TARGET_LABEL_MAPPING,
    COLUMN_ALIASES,
    LOGGING_CONFIG,
    ProjectConfigurationError
)


# --------------------------------------------------------------------------
# Custom exceptions
# --------------------------------------------------------------------------

class ProjectError(RuntimeError):
    """Base project exception."""


class ProjectFileError(ProjectError):
    """Raised when a project file operation fails."""


class DatasetValidationError(ProjectError):
    """Raised when dataset validation fails."""


class ArtifactIntegrityError(ProjectError):
    """Raised when artifact integrity verification fails."""


# --------------------------------------------------------------------------
# Date, time and execution utilities
# --------------------------------------------------------------------------

def utc_timestamp() -> str:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def format_duration(seconds: float) -> str:
    """Format an execution duration."""

    return f"{max(0.0, float(seconds)):.2f} seconds"


@contextmanager
def execution_timer(
    operation_name: str
) -> Iterator[dict[str, Any]]:
    """Measure execution time and operation status."""

    started = time.perf_counter()

    result = {
        "operation": operation_name,
        "started_at": utc_timestamp(),
        "status": "RUNNING"
    }

    try:
        yield result
        result["status"] = "SUCCESS"

    except Exception:
        result["status"] = "FAILED"
        raise

    finally:
        result["duration_seconds"] = round(
            time.perf_counter() - started,
            2
        )

        result["completed_at"] = utc_timestamp()


# --------------------------------------------------------------------------
# Logging utilities
# --------------------------------------------------------------------------

def get_project_logger() -> logging.Logger:
    """Return the shared application logger."""

    return logging.getLogger(
        LOGGING_CONFIG["logger_name"]
    )


def configure_logging(
    level: str | None = None
) -> logging.Logger:
    """Configure idempotent console logging."""

    logger = get_project_logger()

    configured_level = (
        level or LOGGING_CONFIG["level"]
    ).upper()

    if configured_level not in {
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    }:
        raise ProjectConfigurationError(
            f"Invalid logging level: {configured_level}"
        )

    logger.setLevel(configured_level)
    logger.propagate = False

    if not any(
        handler.get_name() == "portable_console"
        for handler in logger.handlers
    ):

        handler = logging.StreamHandler()

        handler.set_name("portable_console")

        formatter = logging.Formatter(
            "%(asctime)s UTC | %(levelname)-8s | %(message)s"
        )

        formatter.converter = time.gmtime

        handler.setFormatter(formatter)

        logger.addHandler(handler)

    return logger


def log_message(
    message: str,
    level: str = "INFO"
) -> None:
    """Record a project event without logging credentials."""

    logger = get_project_logger()

    if not logger.handlers:
        logger = configure_logging()

    log_level = getattr(
        logging, level.upper(), logging.INFO
    )

    logger.log(log_level, message)


# --------------------------------------------------------------------------
# Safe path and directory utilities
# --------------------------------------------------------------------------

def validate_safe_path(
    path: str | Path,
    allowed_root: str | Path = PROJECT_ROOT
) -> Path:
    """Reject paths outside the allowed project root."""

    root = Path(allowed_root).expanduser().resolve()

    candidate = Path(path).expanduser()

    if not candidate.is_absolute():
        candidate = root / candidate

    resolved = candidate.resolve()

    if not resolved.is_relative_to(root):
        raise ProjectFileError(
            f"Path escapes allowed root: {path}"
        )

    return resolved


def ensure_directory(
    directory_path: str | Path,
    allowed_root: str | Path = PROJECT_ROOT
) -> Path:
    """Create a directory safely and idempotently."""

    path = validate_safe_path(
        directory_path, allowed_root
    )

    if path.exists() and not path.is_dir():
        raise ProjectFileError(
            f"Path is not a directory: {path}"
        )

    path.mkdir(parents=True, exist_ok=True)

    return path


def validate_file_exists(
    file_path: str | Path,
    require_nonempty: bool = True
) -> Path:
    """Verify that a readable file exists."""

    path = Path(file_path).expanduser().resolve()

    if not path.is_file():
        raise ProjectFileError(
            f"File not found: {path}"
        )

    if require_nonempty and path.stat().st_size == 0:
        raise ProjectFileError(
            f"File is empty: {path}"
        )

    with path.open("rb") as handle:
        handle.read(1)

    return path


# --------------------------------------------------------------------------
# File checksum and metadata utilities
# --------------------------------------------------------------------------

def calculate_file_checksum(
    file_path: str | Path,
    algorithm: str = "sha256",
    chunk_size: int = 1024 * 1024
) -> str:
    """Calculate a file checksum without loading the entire file."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    path = validate_file_exists(
        file_path, require_nonempty=False
    )

    digest = hashlib.new(algorithm)

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(chunk_size), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def verify_file_checksum(
    file_path: str | Path,
    expected_checksum: str,
    algorithm: str = "sha256"
) -> bool:
    """Raise an exception when file integrity verification fails."""

    actual_checksum = calculate_file_checksum(
        file_path, algorithm
    )

    if not hmac.compare_digest(
        actual_checksum.lower(),
        expected_checksum.lower()
    ):
        raise ArtifactIntegrityError(
            f"Checksum mismatch: {Path(file_path).name}"
        )

    return True


def get_file_metadata(
    file_path: str | Path
) -> dict[str, Any]:
    """Return file metadata and its SHA-256 checksum."""

    path = validate_file_exists(
        file_path, require_nonempty=False
    )

    return {
        "path": str(path),
        "filename": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": calculate_file_checksum(path),
        "verified_at_utc": utc_timestamp()
    }


# --------------------------------------------------------------------------
# Safe artifact persistence
# --------------------------------------------------------------------------

@contextmanager
def staged_file_write(
    destination: str | Path,
    allowed_root: str | Path = PROJECT_ROOT,
    overwrite: bool = False
) -> Iterator[Path]:
    """Stage file writes before publishing the destination."""

    path = validate_safe_path(
        destination, allowed_root
    )

    ensure_directory(path.parent, allowed_root)

    if path.exists() and not overwrite:
        raise ProjectFileError(
            f"Destination already exists: {path}"
        )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}_",
        suffix=path.suffix,
        dir=path.parent
    )

    os.close(descriptor)

    temporary_path = Path(temporary_name)

    try:

        yield temporary_path

        if overwrite:

            os.replace(temporary_path, path)

        else:

            # Exclusive creation prevents silent overwrites.
            created_destination = False

            try:

                with path.open("xb") as output:

                    created_destination = True

                    with temporary_path.open("rb") as source:
                        shutil.copyfileobj(source, output)

            except Exception:

                if created_destination:
                    path.unlink(missing_ok=True)

                raise

    finally:

        temporary_path.unlink(missing_ok=True)


def safe_write_text(
    content: str,
    destination: str | Path,
    allowed_root: str | Path = PROJECT_ROOT,
    overwrite: bool = False,
    encoding: str = "utf-8"
) -> dict[str, Any]:
    """Persist text using staged file operations."""

    with staged_file_write(
        destination,
        allowed_root,
        overwrite
    ) as temporary_path:

        temporary_path.write_text(
            content, encoding=encoding
        )

    return get_file_metadata(
        validate_safe_path(destination, allowed_root)
    )


def json_serializer(value: Any) -> Any:
    """Convert supported non-native objects to JSON values."""

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, datetime):
        return value.isoformat()

    raise TypeError(
        f"Unsupported JSON type: {type(value).__name__}"
    )


def save_json_artifact(
    data: Any,
    destination: str | Path,
    allowed_root: str | Path = PROJECT_ROOT,
    overwrite: bool = False
) -> dict[str, Any]:
    """Save a standards-compliant JSON artifact."""

    content = json.dumps(
        data,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
        default=json_serializer
    )

    return safe_write_text(
        content + "\n",
        destination,
        allowed_root,
        overwrite
    )


def load_json_artifact(
    file_path: str | Path
) -> Any:
    """Read a JSON artifact."""

    path = validate_file_exists(file_path)

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_csv_artifact(
    dataframe: pd.DataFrame,
    destination: str | Path,
    allowed_root: str | Path = PROJECT_ROOT,
    overwrite: bool = False,
    index: bool = False
) -> dict[str, Any]:
    """Save a DataFrame without rounding its numerical values."""

    with staged_file_write(
        destination,
        allowed_root,
        overwrite
    ) as temporary_path:

        dataframe.to_csv(
            temporary_path,
            index=index,
            encoding="utf-8"
        )

    return get_file_metadata(
        validate_safe_path(destination, allowed_root)
    )


# --------------------------------------------------------------------------
# Dataset column normalization
# --------------------------------------------------------------------------

def normalize_column_name(column_name: str) -> str:
    """Normalize a column name for alias matching."""

    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(column_name).strip().casefold()
    )


def build_column_alias_lookup() -> dict[str, str]:
    """Build a collision-checked canonical column lookup."""

    lookup = {}

    for canonical_name, aliases in COLUMN_ALIASES.items():

        for alias in aliases:

            normalized = normalize_column_name(alias)

            if (
                normalized in lookup
                and lookup[normalized] != canonical_name
            ):
                raise ProjectConfigurationError(
                    f"Ambiguous column alias: {alias}"
                )

            lookup[normalized] = canonical_name

    return lookup


COLUMN_ALIAS_LOOKUP = build_column_alias_lookup()


def standardize_dataset_columns(
    dataframe: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return a canonicalized copy and its column mapping."""

    if dataframe.columns.duplicated().any():
        raise DatasetValidationError(
            "Duplicate original column names detected."
        )

    mapping = {
        column: COLUMN_ALIAS_LOOKUP.get(
            normalize_column_name(column),
            column
        )
        for column in dataframe.columns
    }

    standardized = dataframe.rename(
        columns=mapping
    ).copy(deep=True)

    if standardized.columns.duplicated().any():
        raise DatasetValidationError(
            "Column alias normalization created "
            "duplicate canonical columns."
        )

    return standardized, mapping


def validate_expected_columns(
    dataframe: pd.DataFrame,
    expected_columns: list[str] | None = None,
    allow_unexpected: bool = False
) -> dict[str, Any]:
    """Validate expected, unexpected and duplicate columns."""

    expected = list(
        EXPECTED_COLUMNS
        if expected_columns is None
        else expected_columns
    )

    actual = list(dataframe.columns)

    missing = [
        column for column in expected
        if column not in actual
    ]

    unexpected = [
        column for column in actual
        if column not in expected
    ]

    duplicate = (
        dataframe.columns[
            dataframe.columns.duplicated()
        ].tolist()
    )

    valid = (
        not missing
        and not duplicate
        and (allow_unexpected or not unexpected)
    )

    return {
        "valid": bool(valid),
        "expected_columns": expected,
        "actual_columns": actual,
        "missing_columns": missing,
        "unexpected_columns": unexpected,
        "duplicate_columns": duplicate
    }


# --------------------------------------------------------------------------
# Dataset loading
# --------------------------------------------------------------------------

def load_csv_dataset(
    file_path: str | Path,
    encoding: str | None = None,
    delimiter: str | None = None
) -> pd.DataFrame:
    """Load CSV data with strict header validation."""

    path = validate_file_exists(file_path)

    encoding = encoding or DATASET_CONFIG["encoding"]

    delimiter = delimiter or DATASET_CONFIG["delimiter"]

    try:

        with path.open(
            "r", encoding=encoding, newline=""
        ) as handle:

            reader = csv.reader(
                handle, delimiter=delimiter
            )

            header = next(reader, None)

            if not header:
                raise DatasetValidationError(
                    "CSV header is missing."
                )

            if any(
                not column.strip()
                for column in header
            ):
                raise DatasetValidationError(
                    "Empty CSV column name detected."
                )

            if len(header) != len(set(header)):
                raise DatasetValidationError(
                    "Duplicate CSV header names detected."
                )

            # Reject malformed records before pandas
            # can silently interpret them as missing values.
            for row in reader:

                if not row:
                    continue

                if len(row) != len(header):
                    raise DatasetValidationError(
                        f"Malformed CSV record near "
                        f"line {reader.line_num}."
                    )

        dataframe = pd.read_csv(
            path,
            encoding=encoding,
            sep=delimiter,
            on_bad_lines="error"
        )

    except (
        OSError,
        UnicodeError,
        csv.Error,
        pd.errors.ParserError,
        pd.errors.EmptyDataError
    ) as error:

        raise DatasetValidationError(
            f"Unable to load CSV dataset: {error}"
        ) from error

    if dataframe.empty:
        raise DatasetValidationError(
            "Dataset contains no observations."
        )

    return dataframe


# --------------------------------------------------------------------------
# Numerical diagnostics
# --------------------------------------------------------------------------

def analyze_numeric_column(
    series: pd.Series
) -> dict[str, Any]:
    """Distinguish missing, invalid, Boolean and infinite values."""

    original_missing = series.isna()

    boolean_mask = series.map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).astype(bool)

    converted = pd.to_numeric(
        series.mask(boolean_mask),
        errors="coerce"
    )

    numeric_array = converted.to_numpy(
        dtype=float, na_value=np.nan
    )

    positive_infinity = pd.Series(
        np.isposinf(numeric_array),
        index=series.index
    )

    negative_infinity = pd.Series(
        np.isneginf(numeric_array),
        index=series.index
    )

    conversion_failure = (
        ~original_missing
        & ~boolean_mask
        & converted.isna()
    )

    finite_mask = pd.Series(
        np.isfinite(numeric_array),
        index=series.index
    )

    unusable_mask = (
        original_missing
        | boolean_mask
        | conversion_failure
        | positive_infinity
        | negative_infinity
    )

    return {
        "numeric_series": converted,
        "original_missing_mask": original_missing,
        "boolean_mask": boolean_mask,
        "conversion_failure_mask": conversion_failure,
        "positive_infinity_mask": positive_infinity,
        "negative_infinity_mask": negative_infinity,
        "finite_mask": finite_mask,
        "unusable_mask": unusable_mask
    }


# --------------------------------------------------------------------------
# Target validation
# --------------------------------------------------------------------------

def validate_target_column(
    dataframe: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    valid_values: list[int] | None = None,
    require_both_classes: bool = True
) -> dict[str, Any]:
    """Validate the binary target without modifying the input."""

    valid_values = list(
        VALID_TARGET_VALUES
        if valid_values is None
        else valid_values
    )

    if target_column not in dataframe.columns:

        return {
            "valid": False,
            "error": f"Missing target column: {target_column}",
            "class_counts": {}
        }

    target = dataframe[target_column]

    diagnostics = analyze_numeric_column(target)

    converted = diagnostics["numeric_series"]

    valid_mask = (
        diagnostics["finite_mask"]
        & converted.isin(valid_values)
    )

    missing_count = int(target.isna().sum())

    invalid_count = int(
        (~target.isna() & ~valid_mask).sum()
    )

    class_counts = {
        int(value): int(
            (valid_mask & converted.eq(value)).sum()
        )
        for value in valid_values
    }

    missing_classes = [
        value for value, count in class_counts.items()
        if count == 0
    ]

    valid = (
        len(target) > 0
        and missing_count == 0
        and invalid_count == 0
        and (
            not require_both_classes
            or not missing_classes
        )
    )

    return {
        "valid": bool(valid),
        "total_observations": int(len(target)),
        "missing_values": missing_count,
        "invalid_values": invalid_count,
        "class_counts": class_counts,
        "missing_classes": missing_classes,
        "valid_values": valid_values
    }


# --------------------------------------------------------------------------
# Data quality summaries
# --------------------------------------------------------------------------

def generate_data_quality_summary(
    dataframe: pd.DataFrame
) -> pd.DataFrame:
    """Generate feature-level data quality diagnostics."""

    records = []

    for feature in FEATURE_COLUMNS:

        if feature not in dataframe.columns:
            raise DatasetValidationError(
                f"Missing sensor feature: {feature}"
            )

        diagnostics = analyze_numeric_column(
            dataframe[feature]
        )

        total_rows = len(dataframe)

        finite_count = int(
            diagnostics["finite_mask"].sum()
        )

        records.append({
            "Feature": feature,
            "Data Type": str(dataframe[feature].dtype),
            "Total Observations": total_rows,
            "Missing Values": int(
                diagnostics["original_missing_mask"].sum()
            ),
            "Conversion Failures": int(
                diagnostics["conversion_failure_mask"].sum()
            ),
            "Boolean Values": int(
                diagnostics["boolean_mask"].sum()
            ),
            "Positive Infinity": int(
                diagnostics["positive_infinity_mask"].sum()
            ),
            "Negative Infinity": int(
                diagnostics["negative_infinity_mask"].sum()
            ),
            "Unusable Values": int(
                diagnostics["unusable_mask"].sum()
            ),
            "Finite Values": finite_count,
            "Finite Percentage": (
                finite_count / total_rows * 100
                if total_rows else 0.0
            )
        })

    return pd.DataFrame(records)


def calculate_class_distribution(
    dataframe: pd.DataFrame
) -> pd.DataFrame:
    """Calculate validated target class frequencies."""

    validation = validate_target_column(dataframe)

    if not validation["valid"]:
        raise DatasetValidationError(
            "Cannot calculate distribution for invalid target."
        )

    total_rows = len(dataframe)

    return pd.DataFrame([
        {
            "Class": class_value,
            "Engine Condition": TARGET_LABEL_MAPPING[
                class_value
            ],
            "Observation Count": count,
            "Percentage": count / total_rows * 100
        }
        for class_value, count
        in validation["class_counts"].items()
    ])


# --------------------------------------------------------------------------
# Public dataset validation entry point
# --------------------------------------------------------------------------

def validate_dataset(
    dataframe: pd.DataFrame
) -> dict[str, Any]:
    """Validate schema, target and usable feature coverage."""

    canonical, mapping = standardize_dataset_columns(
        dataframe
    )

    schema_result = validate_expected_columns(canonical)

    if not schema_result["valid"]:

        return {
            "valid": False,
            "schema": schema_result,
            "column_mapping": mapping,
            "errors": ["Dataset schema validation failed."]
        }

    canonical = canonical.loc[:, EXPECTED_COLUMNS].copy()

    target_result = validate_target_column(canonical)

    quality_summary = generate_data_quality_summary(
        canonical
    )

    unusable_features = quality_summary.loc[
        quality_summary["Finite Values"].eq(0),
        "Feature"
    ].tolist()

    errors = []

    if not target_result["valid"]:
        errors.append("Target validation failed.")

    if unusable_features:
        errors.append(
            f"Features without finite values: "
            f"{unusable_features}"
        )

    warnings = []

    unusable_values = int(
        quality_summary["Unusable Values"].sum()
    )

    duplicate_rows = int(
        canonical.duplicated(keep="first").sum()
    )

    if unusable_values:
        warnings.append(
            f"{unusable_values} unusable sensor values."
        )

    if duplicate_rows:
        warnings.append(
            f"{duplicate_rows} redundant duplicate rows."
        )

    return {
        "valid": not errors,
        "schema": schema_result,
        "target": target_result,
        "column_mapping": mapping,
        "total_observations": int(len(canonical)),
        "total_columns": int(canonical.shape[1]),
        "redundant_duplicate_rows": duplicate_rows,
        "unusable_sensor_values": unusable_values,
        "quality_summary": quality_summary,
        "canonical_dataframe": canonical,
        "warnings": warnings,
        "errors": errors
    }
