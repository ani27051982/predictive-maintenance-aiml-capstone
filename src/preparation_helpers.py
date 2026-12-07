"""
Portable predictive maintenance data preparation helpers.

Generated from the tested notebook preparation implementation.
This module has no Google Colab or Google Drive dependency.
"""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedGroupKFold,
)

from . import config as project_config
from . import utils as project_utils


# Reuse the existing portable project exception classes where
# available. Fallback classes maintain standalone compatibility.

ProjectError = getattr(
    project_utils,
    "ProjectError",
    RuntimeError,
)

ProjectConfigurationError = getattr(
    project_utils,
    "ProjectConfigurationError",
    ValueError,
)

DatasetValidationError = getattr(
    project_utils,
    "DatasetValidationError",
    ValueError,
)

ArtifactIntegrityError = getattr(
    project_utils,
    "ArtifactIntegrityError",
    RuntimeError,
)


# Runtime configuration is initialized explicitly by the CLI.

FEATURE_COLUMNS = []
EXPECTED_COLUMNS = []
TARGET_COLUMN = None
VALID_TARGET_VALUES = []
TARGET_LABEL_MAPPING = {}

PREPARATION_SCHEMA_CONFIG = {}
PREPARATION_NUMERICAL_CONFIG = {}
PREPARATION_SPLIT_CONFIG = {}
PREPARATION_PERSISTENCE_CONFIG = {}


def configure_preparation(configuration):
    """Initialize portable helper configuration."""

    global FEATURE_COLUMNS
    global EXPECTED_COLUMNS
    global TARGET_COLUMN
    global VALID_TARGET_VALUES
    global TARGET_LABEL_MAPPING
    global PREPARATION_SCHEMA_CONFIG
    global PREPARATION_NUMERICAL_CONFIG
    global PREPARATION_SPLIT_CONFIG
    global PREPARATION_PERSISTENCE_CONFIG

    PREPARATION_SCHEMA_CONFIG = configuration["schema"]
    PREPARATION_NUMERICAL_CONFIG = configuration["numerical"]
    PREPARATION_SPLIT_CONFIG = configuration["split"]

    FEATURE_COLUMNS = list(
        PREPARATION_SCHEMA_CONFIG["feature_columns"]
    )

    TARGET_COLUMN = (
        PREPARATION_SCHEMA_CONFIG["target_column"]
    )

    EXPECTED_COLUMNS = list(
        PREPARATION_SCHEMA_CONFIG["expected_columns"]
    )

    VALID_TARGET_VALUES = list(
        PREPARATION_SCHEMA_CONFIG["valid_target_values"]
    )

    TARGET_LABEL_MAPPING = {
        int(key): value
        for key, value in (
            PREPARATION_SCHEMA_CONFIG[
                "target_label_mapping"
            ].items()
        )
    }

    PREPARATION_PERSISTENCE_CONFIG = {
        "encoding": "utf-8",
        "delimiter": ",",
        "float_format": "%.17g",
        "float_precision": "round_trip",
        "line_terminator": "\n",
        "missing_value_representation": "",
    }

    if EXPECTED_COLUMNS != FEATURE_COLUMNS + [TARGET_COLUMN]:
        raise ProjectConfigurationError(
            "Invalid canonical schema configuration."
        )

    if set(VALID_TARGET_VALUES) != {0, 1}:
        raise ProjectConfigurationError(
            "Expected binary target values 0 and 1."
        )

    if len(FEATURE_COLUMNS) != 6:
        raise ProjectConfigurationError(
            "Expected six registered numerical features."
        )

    if len(set(EXPECTED_COLUMNS)) != len(EXPECTED_COLUMNS):
        raise ProjectConfigurationError(
            "Duplicate canonical column names."
        )

    return True


def validate_file_exists(file_path, require_nonempty=True):
    """Delegate file validation to the portable project utility."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(str(file_path))

    if require_nonempty and file_path.stat().st_size == 0:
        raise DatasetValidationError(
            f"Empty file: {file_path.name}"
        )

    return file_path


def validate_preparation_schema(dataframe):
    """Validate exact canonical schema and column ordering."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "Expected a pandas DataFrame."
        )

    if dataframe.empty:
        raise DatasetValidationError(
            "Preparation dataset is empty."
        )

    if not dataframe.columns.is_unique:
        raise DatasetValidationError(
            "Duplicate dataset columns detected."
        )

    expected_columns = PREPARATION_SCHEMA_CONFIG[
        "expected_columns"
    ]

    actual_columns = list(dataframe.columns)

    missing_columns = [
        column
        for column in expected_columns
        if column not in actual_columns
    ]

    unexpected_columns = [
        column
        for column in actual_columns
        if column not in expected_columns
    ]

    if missing_columns or unexpected_columns:
        raise DatasetValidationError(
            f"Schema mismatch. Missing: {missing_columns}; "
            f"Unexpected: {unexpected_columns}"
        )

    if actual_columns != expected_columns:
        raise DatasetValidationError(
            "Canonical column ordering is incorrect."
        )

    return True


def normalize_preparation_sensor_series(series):
    """Normalize sensor values without fitting learned parameters."""

    if not isinstance(series, pd.Series):
        raise TypeError(
            "Sensor input must be a pandas Series."
        )

    original = series.copy(deep=True)

    original_missing_mask = original.isna()

    boolean_mask = original.map(
        lambda value: isinstance(
            value,
            (bool, np.bool_)
        )
    ).astype(bool)

    # Boolean values must not become numerical 0 or 1.

    sanitized = original.mask(boolean_mask)

    converted = pd.to_numeric(
        sanitized,
        errors="coerce"
    ).astype("float64")

    conversion_failure_mask = (
        converted.isna()
        & ~original_missing_mask
        & ~boolean_mask
    )

    positive_infinity_mask = pd.Series(
        np.isposinf(converted.to_numpy()),
        index=converted.index
    )

    negative_infinity_mask = pd.Series(
        np.isneginf(converted.to_numpy()),
        index=converted.index
    )

    normalized = converted.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Canonicalize signed zero for consistent feature grouping.

    normalized = normalized.mask(
        normalized.eq(0),
        0.0
    )

    diagnostics = {
        "Total Observations": int(len(original)),
        "Original Missing Values": int(
            original_missing_mask.sum()
        ),
        "Boolean Values": int(
            boolean_mask.sum()
        ),
        "Conversion Failures": int(
            conversion_failure_mask.sum()
        ),
        "Positive Infinity": int(
            positive_infinity_mask.sum()
        ),
        "Negative Infinity": int(
            negative_infinity_mask.sum()
        ),
        "Final Missing Values": int(
            normalized.isna().sum()
        ),
        "Finite Values": int(
            np.isfinite(normalized.to_numpy()).sum()
        )
    }

    if (
        diagnostics["Final Missing Values"]
        + diagnostics["Finite Values"]
        != len(original)
    ):
        raise DatasetValidationError(
            "Numerical normalization counts do not reconcile."
        )

    return normalized, diagnostics


def normalize_preparation_target(series):
    """Validate binary target labels without target imputation."""

    if not isinstance(series, pd.Series):
        raise TypeError(
            "Target input must be a pandas Series."
        )

    if series.empty:
        raise DatasetValidationError(
            "Target series is empty."
        )

    boolean_mask = series.map(
        lambda value: isinstance(
            value,
            (bool, np.bool_)
        )
    )

    if boolean_mask.any():
        raise DatasetValidationError(
            "Boolean target labels are not permitted."
        )

    converted = pd.to_numeric(
        series,
        errors="coerce"
    ).astype("float64")

    values = converted.to_numpy()

    if not np.isfinite(values).all():
        raise DatasetValidationError(
            "Target contains missing, invalid or non-finite labels."
        )

    if not np.equal(
        values,
        np.floor(values)
    ).all():
        raise DatasetValidationError(
            "Target contains non-integral labels."
        )

    valid_values = set(
        PREPARATION_SCHEMA_CONFIG["valid_target_values"]
    )

    if not set(converted.unique()).issubset(valid_values):
        raise DatasetValidationError(
            "Target contains unsupported class values."
        )

    return converted.astype(
        PREPARATION_NUMERICAL_CONFIG["target_dtype"]
    ).rename(TARGET_COLUMN)


def generate_preparation_feature_group_ids(feature_dataframe):
    """
    Generate SHA-256 identifiers for canonical feature vectors.

    Identical float64 feature vectors receive identical identifiers.
    Missing values and signed zero are normalized consistently.
    Target labels and DataFrame indices are excluded.
    """

    if not isinstance(feature_dataframe, pd.DataFrame):
        raise TypeError(
            "Feature input must be a pandas DataFrame."
        )

    if list(feature_dataframe.columns) != list(FEATURE_COLUMNS):
        raise DatasetValidationError(
            "Feature group generation requires canonical feature order."
        )

    if TARGET_COLUMN in feature_dataframe.columns:
        raise DatasetValidationError(
            "Target leakage detected during feature group generation."
        )

    values = feature_dataframe.to_numpy(
        dtype=np.float64,
        copy=True
    )

    if np.isinf(values).any():
        raise DatasetValidationError(
            "Infinite values must be normalized before grouping."
        )

    # Normalize negative zero and NaN representations.

    values[values == 0.0] = 0.0
    values[np.isnan(values)] = np.nan

    # Explicit little-endian float64 ensures stable byte encoding.

    canonical_values = np.ascontiguousarray(
        values,
        dtype="<f8"
    )

    schema_prefix = json.dumps(
        list(FEATURE_COLUMNS),
        separators=(",", ":")
    ).encode("utf-8")

    group_ids = [
        hashlib.sha256(
            schema_prefix + b"\x00" + row.tobytes()
        ).hexdigest()
        for row in canonical_values
    ]

    return pd.Series(
        group_ids,
        index=feature_dataframe.index,
        name="Feature_Group_ID",
        dtype="object"
    )


def analyze_preparation_duplicate_groups(dataframe):
    """Analyze redundant rows and repeated or conflicting vectors."""

    validate_preparation_schema(dataframe)

    target = normalize_preparation_target(
        dataframe[TARGET_COLUMN]
    )

    group_ids = generate_preparation_feature_group_ids(
        dataframe[FEATURE_COLUMNS]
    )

    diagnostic_frame = pd.DataFrame({
        "Feature_Group_ID": group_ids.to_numpy(),
        "Target": target.to_numpy()
    })

    group_summary = (
        diagnostic_frame
        .groupby("Feature_Group_ID", sort=False)
        .agg(
            Observation_Count=("Target", "size"),
            Distinct_Target_Count=("Target", "nunique")
        )
        .reset_index()
    )

    repeated_groups = group_summary.loc[
        group_summary["Observation_Count"].gt(1)
    ].copy()

    conflicting_groups = group_summary.loc[
        group_summary["Distinct_Target_Count"].gt(1)
    ].copy()

    # Use canonical feature IDs and normalized targets to count
    # redundant full records consistently.

    redundant_mask = diagnostic_frame.duplicated(
        subset=["Feature_Group_ID", "Target"],
        keep="first"
    )

    return {
        "total_rows": int(len(dataframe)),
        "redundant_duplicate_rows": int(
            redundant_mask.sum()
        ),
        "unique_feature_groups": int(
            len(group_summary)
        ),
        "repeated_feature_groups": int(
            len(repeated_groups)
        ),
        "conflicting_label_groups": int(
            len(conflicting_groups)
        ),
        "conflicting_label_rows": int(
            conflicting_groups["Observation_Count"].sum()
        ),
        "group_ids": group_ids,
        "group_summary": group_summary,
        "repeated_groups": repeated_groups,
        "conflicting_groups": conflicting_groups,
        "redundant_mask": pd.Series(
            redundant_mask.to_numpy(),
            index=dataframe.index
        )
    }


def calculate_preparation_percentage(numerator, denominator):
    """Calculate a percentage safely without division by zero."""

    numerator = float(numerator)
    denominator = float(denominator)

    if not np.isfinite(numerator) or not np.isfinite(denominator):
        raise ValueError(
            "Percentage inputs must be finite."
        )

    if numerator < 0 or denominator < 0:
        raise ValueError(
            "Percentage inputs cannot be negative."
        )

    if denominator == 0:
        if numerator != 0:
            raise ValueError(
                "Nonzero numerator with zero denominator."
            )
        return 0.0

    return numerator / denominator * 100.0


def summarize_preparation_class_distribution(
    target,
    dataset_name
):
    """Generate consistent binary class counts and percentages."""

    target = normalize_preparation_target(target)

    records = []

    for class_value in VALID_TARGET_VALUES:

        count = int(
            target.eq(class_value).sum()
        )

        records.append({
            "Dataset": dataset_name,
            "Class": int(class_value),
            "Engine Condition": TARGET_LABEL_MAPPING[class_value],
            "Observation Count": count,
            "Percentage": calculate_preparation_percentage(
                count,
                len(target)
            )
        })

    return pd.DataFrame(records)


def validate_preparation_partition_isolation(
    train_row_ids,
    test_row_ids,
    train_group_ids,
    test_group_ids,
    expected_total_rows,
    expected_source_row_ids=None
):
    """Validate row reconciliation and cross-partition isolation."""

    train_row_ids = list(train_row_ids)
    test_row_ids = list(test_row_ids)
    train_group_ids = list(train_group_ids)
    test_group_ids = list(test_group_ids)

    train_rows = set(train_row_ids)
    test_rows = set(test_row_ids)

    train_groups = set(train_group_ids)
    test_groups = set(test_group_ids)

    row_overlap = train_rows.intersection(test_rows)
    group_overlap = train_groups.intersection(test_groups)

    checks = {
        "Training partition nonempty":
            len(train_row_ids) > 0,

        "Test partition nonempty":
            len(test_row_ids) > 0,

        "Training row identifiers unique":
            len(train_rows) == len(train_row_ids),

        "Test row identifiers unique":
            len(test_rows) == len(test_row_ids),

        "Training row identifiers nonmissing":
            not pd.Series(train_row_ids, dtype="object").isna().any(),

        "Test row identifiers nonmissing":
            not pd.Series(test_row_ids, dtype="object").isna().any(),

        "Training group identifiers reconcile":
            len(train_group_ids) == len(train_row_ids),

        "Test group identifiers reconcile":
            len(test_group_ids) == len(test_row_ids),

        "Feature group identifiers valid":
            all(
                isinstance(value, str) and bool(value.strip())
                for value in train_group_ids + test_group_ids
            ),

        "Partition row counts reconcile":
            len(train_row_ids) + len(test_row_ids)
            == expected_total_rows,

        "No source-row overlap":
            not row_overlap,

        "No identical feature-vector overlap":
            not group_overlap
    }

    if expected_source_row_ids is not None:

        expected_ids = list(expected_source_row_ids)

        checks["Exact source-row coverage"] = (
            len(expected_ids) == expected_total_rows
            and len(set(expected_ids)) == expected_total_rows
            and train_rows.union(test_rows) == set(expected_ids)
        )

    validation_df = pd.DataFrame([
        {
            "Validation": name,
            "Status": "PASSED" if passed else "FAILED"
        }
        for name, passed in checks.items()
    ])

    return {
        "passed": bool(all(checks.values())),
        "checks": validation_df,
        "row_overlap_count": len(row_overlap),
        "feature_group_overlap_count": len(group_overlap),
        "train_rows": len(train_row_ids),
        "test_rows": len(test_row_ids)
    }


def create_preparation_partition_indices(
    target,
    feature_group_ids,
    split_config
):
    """
    Generate reproducible training and holdout row positions.

    Use stratified random splitting when feature vectors are unique.

    When repeated feature groups exist, evaluate deterministic
    stratified group-aware candidates using partition size and
    class representation only.

    No model performance or learned preprocessing is used.
    """

    target = normalize_preparation_target(
        target
    ).reset_index(drop=True)

    groups = pd.Series(
        feature_group_ids,
        dtype="object"
    ).reset_index(drop=True)

    total_rows = len(target)

    if total_rows != len(groups):
        raise DatasetValidationError(
            "Target and feature-group lengths differ."
        )

    if groups.isna().any():
        raise DatasetValidationError(
            "Feature-group identifiers contain missing values."
        )

    if not groups.map(
        lambda value: (
            isinstance(value, str)
            and bool(value.strip())
        )
    ).all():
        raise DatasetValidationError(
            "Invalid feature-group identifiers."
        )

    if set(target.unique()) != set(VALID_TARGET_VALUES):
        raise DatasetValidationError(
            "Both target classes are required."
        )

    minimum_count = int(
        split_config["minimum_observations_per_class"]
    )

    class_counts = target.value_counts()

    if int(class_counts.min()) < minimum_count:
        raise DatasetValidationError(
            "Insufficient class representation for splitting."
        )

    test_fraction = float(
        split_config["test_fraction"]
    )

    seed = int(
        split_config["random_seed"]
    )

    maximum_size_deviation = float(
        split_config["maximum_test_fraction_deviation"]
    )

    maximum_class_deviation = float(
        split_config["maximum_class_proportion_deviation"]
    )

    positions = np.arange(
        total_rows,
        dtype=np.int64
    )

    expected_test_rows = math.ceil(
        total_rows * test_fraction
    )

    expected_train_rows = (
        total_rows - expected_test_rows
    )

    number_of_classes = len(
        VALID_TARGET_VALUES
    )

    if min(
        expected_train_rows,
        expected_test_rows
    ) < number_of_classes:
        raise DatasetValidationError(
            "Requested partition sizes cannot represent both classes."
        )

    repeated_groups = bool(
        groups.duplicated(keep=False).any()
    )

    overall_class_proportions = (
        target.value_counts(normalize=True)
        .reindex(VALID_TARGET_VALUES, fill_value=0)
    )

    # --------------------------------------------------------------------------
    # Standard stratified random holdout
    # --------------------------------------------------------------------------

    if not repeated_groups:

        try:

            train_positions, test_positions = train_test_split(
                positions,
                test_size=test_fraction,
                random_state=seed,
                shuffle=True,
                stratify=target.to_numpy()
            )

        except ValueError as error:

            raise DatasetValidationError(
                f"Stratified splitting failed: {error}"
            ) from error

        strategy = "STRATIFIED_RANDOM_HOLDOUT"

        candidate_count = 1

        selected_candidate = {
            "seed": seed,
            "fold": None
        }

    # --------------------------------------------------------------------------
    # Conditional group-aware holdout
    # --------------------------------------------------------------------------

    else:

        if not split_config["enable_group_aware_fallback"]:
            raise DatasetValidationError(
                "Repeated feature groups require group-aware splitting."
            )

        if "StratifiedGroupKFold" not in globals():
            raise ProjectConfigurationError(
                "StratifiedGroupKFold is required for group-aware "
                "splitting. Add it to the centralized Cell 5 imports."
            )

        requested_folds = int(
            split_config["group_aware_candidate_folds"]
        )

        requested_repeats = int(
            split_config["group_aware_candidate_repeats"]
        )

        if requested_folds < 2 or requested_repeats < 1:
            raise ProjectConfigurationError(
                "Invalid group-aware candidate configuration."
            )

        group_target_frame = pd.DataFrame({
            "Group": groups,
            "Target": target
        })

        distinct_groups_per_class = (
            group_target_frame
            .groupby("Target")["Group"]
            .nunique()
        )

        maximum_feasible_folds = min(
            requested_folds,
            int(groups.nunique()),
            int(class_counts.min()),
            int(distinct_groups_per_class.min())
        )

        if maximum_feasible_folds < 2:
            raise DatasetValidationError(
                "Insufficient independent feature groups "
                "for group-aware partitioning."
            )

        candidate_count = 0
        best_candidate = None

        # Candidate selection considers only size and class balance.
        # It never evaluates model performance.

        for repeat_number in range(requested_repeats):

            candidate_seed = (
                seed + repeat_number
            ) % (2**32)

            splitter = StratifiedGroupKFold(
                n_splits=maximum_feasible_folds,
                shuffle=True,
                random_state=candidate_seed
            )

            for fold_number, (
                candidate_train,
                candidate_test
            ) in enumerate(
                splitter.split(
                    positions.reshape(-1, 1),
                    target.to_numpy(),
                    groups.to_numpy()
                ),
                start=1
            ):

                candidate_count += 1

                if (
                    len(candidate_train) == 0
                    or len(candidate_test) == 0
                ):
                    continue

                train_target = target.iloc[
                    candidate_train
                ]

                test_target = target.iloc[
                    candidate_test
                ]

                if (
                    set(train_target.unique())
                    != set(VALID_TARGET_VALUES)
                    or set(test_target.unique())
                    != set(VALID_TARGET_VALUES)
                ):
                    continue

                candidate_train_groups = set(
                    groups.iloc[candidate_train]
                )

                candidate_test_groups = set(
                    groups.iloc[candidate_test]
                )

                if candidate_train_groups.intersection(
                    candidate_test_groups
                ):
                    continue

                candidate_test_fraction = (
                    len(candidate_test) / total_rows
                )

                size_deviation = abs(
                    candidate_test_fraction
                    - test_fraction
                )

                train_proportions = (
                    train_target.value_counts(normalize=True)
                    .reindex(
                        VALID_TARGET_VALUES,
                        fill_value=0
                    )
                )

                test_proportions = (
                    test_target.value_counts(normalize=True)
                    .reindex(
                        VALID_TARGET_VALUES,
                        fill_value=0
                    )
                )

                train_class_deviation = float(
                    (
                        train_proportions
                        - overall_class_proportions
                    ).abs().max()
                )

                test_class_deviation = float(
                    (
                        test_proportions
                        - overall_class_proportions
                    ).abs().max()
                )

                maximum_candidate_class_deviation = max(
                    train_class_deviation,
                    test_class_deviation
                )

                if (
                    size_deviation > maximum_size_deviation
                    or maximum_candidate_class_deviation
                    > maximum_class_deviation
                ):
                    continue

                candidate_score = (
                    size_deviation
                    + maximum_candidate_class_deviation
                )

                # Deterministic tie-breaking.

                candidate_rank = (
                    candidate_score,
                    size_deviation,
                    maximum_candidate_class_deviation,
                    candidate_seed,
                    fold_number
                )

                if (
                    best_candidate is None
                    or candidate_rank < best_candidate["rank"]
                ):

                    best_candidate = {
                        "rank": candidate_rank,
                        "train_positions":
                            candidate_train.copy(),
                        "test_positions":
                            candidate_test.copy(),
                        "seed": candidate_seed,
                        "fold": fold_number,
                        "fold_count":
                            maximum_feasible_folds,
                        "size_deviation":
                            float(size_deviation),
                        "class_deviation":
                            maximum_candidate_class_deviation
                    }

        if best_candidate is None:
            raise DatasetValidationError(
                "No group-aware partition satisfied the configured "
                "size, class representation and leakage tolerances."
            )

        train_positions = best_candidate[
            "train_positions"
        ]

        test_positions = best_candidate[
            "test_positions"
        ]

        strategy = "STRATIFIED_GROUP_AWARE_HOLDOUT"

        selected_candidate = {
            "seed": best_candidate["seed"],
            "fold": best_candidate["fold"],
            "fold_count": best_candidate["fold_count"],
            "size_deviation":
                best_candidate["size_deviation"],
            "class_deviation":
                best_candidate["class_deviation"]
        }

    # --------------------------------------------------------------------------
    # Validate selected partition positions
    # --------------------------------------------------------------------------

    train_positions = np.asarray(
        train_positions,
        dtype=np.int64
    )

    test_positions = np.asarray(
        test_positions,
        dtype=np.int64
    )

    train_position_set = set(
        train_positions.tolist()
    )

    test_position_set = set(
        test_positions.tolist()
    )

    if (
        len(train_position_set) != len(train_positions)
        or len(test_position_set) != len(test_positions)
    ):
        raise DatasetValidationError(
            "Duplicate positions detected within a partition."
        )

    if train_position_set.intersection(
        test_position_set
    ):
        raise DatasetValidationError(
            "Training and holdout positions overlap."
        )

    if train_position_set.union(
        test_position_set
    ) != set(positions.tolist()):

        raise DatasetValidationError(
            "Partition positions do not cover the complete dataset."
        )

    if set(
        groups.iloc[train_positions]
    ).intersection(
        set(groups.iloc[test_positions])
    ):
        raise DatasetValidationError(
            "Identical feature vectors cross partitions."
        )

    if (
        set(target.iloc[train_positions].unique())
        != set(VALID_TARGET_VALUES)
        or set(target.iloc[test_positions].unique())
        != set(VALID_TARGET_VALUES)
    ):
        raise DatasetValidationError(
            "Both classes must be represented in each partition."
        )

    return {
        "strategy": strategy,
        "train_positions": train_positions,
        "test_positions": test_positions,
        "group_aware": repeated_groups,
        "candidate_count": candidate_count,
        "selected_candidate": selected_candidate
    }


def calculate_preparation_partition_fingerprint(
    source_row_ids
):
    """Calculate SHA-256 over ordered little-endian int64 row IDs."""

    source_row_ids = pd.Series(
        source_row_ids
    )

    if source_row_ids.isna().any():
        raise DatasetValidationError(
            "Partition row identifiers contain missing values."
        )

    numeric_ids = pd.to_numeric(
        source_row_ids,
        errors="raise"
    )

    if not np.isfinite(
        numeric_ids.to_numpy(dtype=np.float64)
    ).all():
        raise DatasetValidationError(
            "Partition row identifiers must be finite."
        )

    if not numeric_ids.eq(
        np.floor(numeric_ids)
    ).all():
        raise DatasetValidationError(
            "Partition row identifiers must be integral."
        )

    if numeric_ids.lt(0).any():
        raise DatasetValidationError(
            "Partition row identifiers cannot be negative."
        )

    if not numeric_ids.is_unique:
        raise DatasetValidationError(
            "Partition row identifiers must be unique."
        )

    return hashlib.sha256(
        np.asarray(
            numeric_ids,
            dtype="<i8"
        ).tobytes()
    ).hexdigest()


def load_preparation_persisted_dataset(file_path):
    """
    Load a prepared CSV using the canonical schema and explicit
    numerical data types.

    Round-trip float parsing preserves serialized float64 values.
    """

    file_path = Path(file_path)

    validate_file_exists(
        file_path,
        require_nonempty=True
    )

    expected_columns = list(
        PREPARATION_SCHEMA_CONFIG["expected_columns"]
    )

    # Validate the original CSV header before pandas parsing.

    with file_path.open(
        "r",
        encoding=PREPARATION_PERSISTENCE_CONFIG["encoding"],
        newline=""
    ) as source_file:

        reader = csv.reader(
            source_file,
            delimiter=PREPARATION_PERSISTENCE_CONFIG[
                "delimiter"
            ],
            strict=True
        )

        try:
            header = next(reader)

        except StopIteration as error:

            raise DatasetValidationError(
                "Persisted dataset is empty."
            ) from error

        if header != expected_columns:
            raise DatasetValidationError(
                f"Persisted CSV header mismatch: {file_path.name}"
            )

        physical_record_count = 0

        for record_number, record in enumerate(
            reader,
            start=1
        ):

            if len(record) != len(expected_columns):
                raise DatasetValidationError(
                    f"Malformed persisted CSV record: "
                    f"{record_number}"
                )

            physical_record_count += 1

    dtype_mapping = {
        feature: "float64"
        for feature in FEATURE_COLUMNS
    }

    dtype_mapping[TARGET_COLUMN] = "int64"

    try:

        dataframe = pd.read_csv(
            file_path,
            encoding=PREPARATION_PERSISTENCE_CONFIG[
                "encoding"
            ],
            sep=PREPARATION_PERSISTENCE_CONFIG[
                "delimiter"
            ],
            dtype=dtype_mapping,
            float_precision=PREPARATION_PERSISTENCE_CONFIG[
                "float_precision"
            ],
            engine="c",
            keep_default_na=False,
            na_values=[""],
            on_bad_lines="error"
        )

    except (ValueError, TypeError, pd.errors.ParserError) as error:

        raise DatasetValidationError(
            f"Unable to load prepared dataset: "
            f"{file_path.name}: {error}"
        ) from error

    validate_preparation_schema(dataframe)

    if len(dataframe) != physical_record_count:
        raise DatasetValidationError(
            "Persisted CSV record count mismatch."
        )

    normalized_target = normalize_preparation_target(
        dataframe[TARGET_COLUMN]
    )

    pd.testing.assert_series_equal(
        dataframe[TARGET_COLUMN],
        normalized_target,
        check_dtype=True,
        check_exact=True
    )

    if np.isinf(
        dataframe[FEATURE_COLUMNS].to_numpy(
            dtype=np.float64
        )
    ).any():
        raise DatasetValidationError(
            "Persisted dataset contains infinite sensor values."
        )

    return dataframe


def verify_preparation_dataset_roundtrip(
    original_dataframe,
    persisted_dataframe
):
    """Verify exact schema, values, data types and row ordering."""

    validate_preparation_schema(
        original_dataframe
    )

    validate_preparation_schema(
        persisted_dataframe
    )

    original = original_dataframe.reset_index(
        drop=True
    )

    persisted = persisted_dataframe.reset_index(
        drop=True
    )

    try:

        pd.testing.assert_frame_equal(
            original,
            persisted,
            check_dtype=True,
            check_exact=True,
            check_like=False
        )

    except AssertionError as error:

        raise ArtifactIntegrityError(
            "Persisted dataset differs from its "
            "validated in-memory source."
        ) from error

    # Independently compare canonical feature-vector identifiers.

    original_groups = (
        generate_preparation_feature_group_ids(
            original[FEATURE_COLUMNS]
        )
    )

    persisted_groups = (
        generate_preparation_feature_group_ids(
            persisted[FEATURE_COLUMNS]
        )
    )

    if not original_groups.equals(
        persisted_groups
    ):
        raise ArtifactIntegrityError(
            "Feature-vector fingerprints changed "
            "during CSV serialization."
        )

    return True
