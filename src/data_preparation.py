"""
Predictive Maintenance - Standalone Data Preparation.

Author: Animesh Kumar Dubey
Institution: Great Learning

Run from the repository root:

    python -m src.data_preparation

Optional arguments:

    --dataset data/engine_data.csv
    --config config/data_preparation_config.json
    --output-dir artifacts/datasets
    --json

Exit codes:
    0 - Successful execution
    1 - Unexpected execution failure
    2 - Configuration or validation failure
"""

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import shutil
import sys
import tempfile

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as project_config
from . import utils as project_utils
from . import preparation_helpers as helpers


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

LOGGER = logging.getLogger(
    "predictive_maintenance.data_preparation"
)


def configure_logging():
    """Configure standalone structured console logging."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        stream=sys.stderr,
    )


def utc_timestamp():
    """Return an offset-aware UTC timestamp."""

    return datetime.now(
        timezone.utc
    ).isoformat()


def require(condition, message):
    """Raise an explicit validation error when a check fails."""

    if not bool(condition):
        raise helpers.DatasetValidationError(message)


def resolve_repository_path(path):
    """Resolve a path safely within the repository root."""

    path = Path(path)

    if not path.is_absolute():
        path = REPOSITORY_ROOT / path

    path = path.resolve()

    if not path.is_relative_to(REPOSITORY_ROOT):
        raise helpers.ProjectConfigurationError(
            f"Path must remain inside repository: {path}"
        )

    return path


def sha256_file(path):
    """Calculate SHA-256 using the existing portable utility."""

    return project_utils.calculate_file_checksum(
        Path(path)
    )


def write_json(path, payload):
    """Write strict, readable JSON."""

    path = Path(path)

    with path.open("w", encoding="utf-8") as output:
        json.dump(
            payload,
            output,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )
        output.write("\n")


def load_configuration(config_path):
    """Load and validate the portable preparation configuration."""

    with Path(config_path).open(
        "r",
        encoding="utf-8",
    ) as source:
        configuration = json.load(source)

    required_sections = {
        "schema",
        "numerical",
        "duplicates",
        "split",
        "leakage",
        "transformations",
        "registered_dataset",
        "model_handoff",
        "workflow",
    }

    require(
        required_sections.issubset(configuration),
        "Preparation configuration is incomplete.",
    )

    helpers.configure_preparation(configuration)

    split = configuration["split"]
    duplicates = configuration["duplicates"]
    transformations = configuration["transformations"]
    leakage = configuration["leakage"]
    numerical = configuration["numerical"]

    require(
        0 < float(split["test_fraction"]) < 1,
        "Invalid test fraction.",
    )

    require(
        math.isclose(
            float(split["training_fraction"])
            + float(split["test_fraction"]),
            1.0,
            abs_tol=1e-12,
        ),
        "Training and test fractions must sum to one.",
    )

    require(
        0 <= int(split["random_seed"]) < 2**32,
        "Invalid random seed.",
    )

    require(
        bool(split["stratify_by_target"])
        and bool(split["shuffle"]),
        "This implementation requires shuffled stratification.",
    )

    require(
        duplicates["redundant_duplicate_policy"] == "KEEP_FIRST",
        "Unsupported duplicate remediation policy.",
    )

    require(
        duplicates["conflicting_label_policy"] == "FAIL_FOR_REVIEW",
        "Unsupported conflicting-label policy.",
    )

    require(
        not duplicates["arbitrary_target_reassignment_allowed"],
        "Arbitrary target reassignment is prohibited.",
    )

    require(
        not leakage["allow_learned_preprocessing_before_split"],
        "Learned preprocessing before splitting is prohibited.",
    )

    prohibited_transformations = [
        "automatic_outlier_removal",
        "automatic_outlier_clipping",
        "automatic_feature_removal",
        "automatic_feature_engineering",
        "automatic_pca",
        "automatic_scaling_before_split",
        "automatic_imputation_before_split",
        "automatic_oversampling",
        "automatic_undersampling",
    ]

    require(
        not any(
            transformations.get(key, False)
            for key in prohibited_transformations
        ),
        "Unsupported automatic preparation transformation.",
    )

    require(
        numerical["normalize_invalid_numeric_values_to_nan"]
        and numerical["normalize_positive_infinity_to_nan"]
        and numerical["normalize_negative_infinity_to_nan"]
        and numerical["reject_boolean_sensor_values_as_numeric"],
        "Unsupported numerical normalization policy.",
    )

    require(
        0 <= float(
            numerical["maximum_missing_feature_fraction"]
        ) < 1,
        "Invalid missing-value tolerance.",
    )

    require(
        not numerical["round_underlying_sensor_values"],
        "Underlying sensor rounding is prohibited.",
    )

    return configuration


def load_registered_dataset(dataset_path, configuration):
    """Load the registered dataset directly from the repository."""

    dataset_path = Path(dataset_path)

    expected_checksum = configuration[
        "registered_dataset"
    ]["sha256"]

    actual_checksum = sha256_file(dataset_path)

    require(
        actual_checksum == expected_checksum,
        "Registered source dataset checksum mismatch.",
    )

    portable_registered_checksum = getattr(
        project_config,
        "REGISTERED_DATASET_CHECKSUM",
        None,
    )

    if portable_registered_checksum:
        require(
            actual_checksum == portable_registered_checksum,
            "Source checksum differs from portable registration.",
        )

    # Reuse the existing portable Phase 2 validation module.

    raw_dataframe = project_utils.load_csv_dataset(
        dataset_path
    )

    validation = project_utils.validate_dataset(
        raw_dataframe
    )

    require(
        isinstance(validation, dict),
        "Portable validation returned an invalid result.",
    )

    require(
        validation.get("valid", False),
        "Portable source validation failed: "
        + str(validation.get("errors", [])),
    )

    canonical = validation.get(
        "canonical_dataframe"
    )

    require(
        isinstance(canonical, pd.DataFrame),
        "Canonical source DataFrame is unavailable.",
    )

    canonical = canonical[
        helpers.EXPECTED_COLUMNS
    ].copy(deep=True).reset_index(drop=True)

    helpers.validate_preparation_schema(
        canonical
    )

    require(
        len(canonical)
        == configuration[
            "registered_dataset"
        ]["expected_observations"],
        "Registered source row count mismatch.",
    )

    LOGGER.info(
        "Repository dataset loaded: %s rows, %s columns",
        len(canonical),
        len(canonical.columns),
    )

    return canonical


def clean_dataset(dataframe, configuration):
    """Apply deterministic cleaning and preserve row lineage."""

    cleaned = dataframe.copy(
        deep=True
    ).reset_index(drop=True)

    helpers.validate_preparation_schema(
        cleaned
    )

    source_row_ids = pd.Series(
        np.arange(len(cleaned), dtype=np.int64),
        name="Source_Row_ID",
    )

    numerical_records = []

    for feature in helpers.FEATURE_COLUMNS:

        normalized, diagnostics = (
            helpers.normalize_preparation_sensor_series(
                cleaned[feature]
            )
        )

        require(
            normalized.notna().any(),
            f"Entirely missing feature: {feature}",
        )

        require(
            normalized.isna().mean()
            <= configuration["numerical"][
                "maximum_missing_feature_fraction"
            ],
            f"Missing-value tolerance exceeded: {feature}",
        )

        cleaned[feature] = normalized

        numerical_records.append({
            "Feature": feature,
            **diagnostics,
        })

    cleaned[helpers.TARGET_COLUMN] = (
        helpers.normalize_preparation_target(
            cleaned[helpers.TARGET_COLUMN]
        )
    )

    duplicate_analysis = (
        helpers.analyze_preparation_duplicate_groups(
            cleaned
        )
    )

    require(
        duplicate_analysis["conflicting_label_groups"] == 0,
        "Conflicting feature-vector labels require review.",
    )

    redundant_mask = duplicate_analysis[
        "redundant_mask"
    ]

    row_lineage = pd.DataFrame({
        "Source_Row_ID": source_row_ids.to_numpy(),
        "Source_Record_Number": source_row_ids.to_numpy() + 1,
        "Feature_Group_ID":
            duplicate_analysis["group_ids"].to_numpy(),
        "Target":
            cleaned[helpers.TARGET_COLUMN].to_numpy(),
        "Disposition": np.where(
            redundant_mask.to_numpy(),
            "REMOVED",
            "RETAINED",
        ),
    })

    retained_mask = ~redundant_mask

    cleaned_source_ids = source_row_ids.loc[
        retained_mask
    ].reset_index(drop=True)

    cleaned = cleaned.loc[
        retained_mask,
        helpers.EXPECTED_COLUMNS,
    ].copy(deep=True).reset_index(drop=True)

    helpers.validate_preparation_schema(
        cleaned
    )

    post_analysis = (
        helpers.analyze_preparation_duplicate_groups(
            cleaned
        )
    )

    require(
        post_analysis["redundant_duplicate_rows"] == 0,
        "Redundant records remain after cleaning.",
    )

    require(
        post_analysis["conflicting_label_groups"] == 0,
        "Conflicting labels remain after cleaning.",
    )

    require(
        len(cleaned)
        + duplicate_analysis["redundant_duplicate_rows"]
        == len(dataframe),
        "Cleaning row counts do not reconcile.",
    )

    for feature in helpers.FEATURE_COLUMNS:

        require(
            cleaned[feature].notna().any(),
            f"No usable values remain: {feature}",
        )

        require(
            cleaned[feature].isna().mean()
            <= configuration["numerical"][
                "maximum_missing_feature_fraction"
            ],
            f"Post-cleaning missing tolerance exceeded: {feature}",
        )

    require(
        set(cleaned[helpers.TARGET_COLUMN].unique())
        == set(helpers.VALID_TARGET_VALUES),
        "Both target classes must remain after cleaning.",
    )

    LOGGER.info(
        "Cleaning completed: %s retained, %s duplicates removed",
        len(cleaned),
        duplicate_analysis["redundant_duplicate_rows"],
    )

    return {
        "cleaned_dataframe": cleaned,
        "source_row_ids": cleaned_source_ids,
        "feature_group_ids": post_analysis["group_ids"],
        "row_lineage": row_lineage,
        "numerical_diagnostics": numerical_records,
        "removed_duplicate_rows":
            duplicate_analysis["redundant_duplicate_rows"],
        "remaining_repeated_groups":
            post_analysis["repeated_feature_groups"],
    }


def split_dataset(cleaning_result, configuration):
    """Generate reproducible leakage-aware dataset partitions."""

    cleaned = cleaning_result[
        "cleaned_dataframe"
    ]

    features = cleaned[
        helpers.FEATURE_COLUMNS
    ]

    target = cleaned[
        helpers.TARGET_COLUMN
    ]

    source_ids = cleaning_result[
        "source_row_ids"
    ]

    feature_groups = (
        helpers.generate_preparation_feature_group_ids(
            features
        )
    )

    split_result = (
        helpers.create_preparation_partition_indices(
            target,
            feature_groups,
            configuration["split"],
        )
    )

    train_positions = split_result[
        "train_positions"
    ]

    test_positions = split_result[
        "test_positions"
    ]

    train = cleaned.iloc[
        train_positions
    ].copy(deep=True).reset_index(drop=True)

    test = cleaned.iloc[
        test_positions
    ].copy(deep=True).reset_index(drop=True)

    train_source_ids = source_ids.iloc[
        train_positions
    ].reset_index(drop=True)

    test_source_ids = source_ids.iloc[
        test_positions
    ].reset_index(drop=True)

    train_groups = (
        helpers.generate_preparation_feature_group_ids(
            train[helpers.FEATURE_COLUMNS]
        )
    )

    test_groups = (
        helpers.generate_preparation_feature_group_ids(
            test[helpers.FEATURE_COLUMNS]
        )
    )

    isolation = (
        helpers.validate_preparation_partition_isolation(
            train_row_ids=train_source_ids,
            test_row_ids=test_source_ids,
            train_group_ids=train_groups,
            test_group_ids=test_groups,
            expected_total_rows=len(cleaned),
            expected_source_row_ids=source_ids,
        )
    )

    require(
        isolation["passed"],
        "Partition isolation validation failed.",
    )

    require(
        train[helpers.FEATURE_COLUMNS].notna().any().all(),
        "Training partition contains an entirely missing feature.",
    )

    expected_fraction = float(
        configuration["split"]["test_fraction"]
    )

    actual_fraction = len(test) / len(cleaned)

    require(
        abs(actual_fraction - expected_fraction)
        <= configuration["split"][
            "maximum_test_fraction_deviation"
        ],
        "Holdout size exceeds configured tolerance.",
    )

    overall_proportions = (
        target.value_counts(normalize=True)
        .reindex(
            helpers.VALID_TARGET_VALUES,
            fill_value=0,
        )
    )

    class_deviations = []

    for partition in [train, test]:

        require(
            set(partition[helpers.TARGET_COLUMN].unique())
            == set(helpers.VALID_TARGET_VALUES),
            "Partition does not contain both target classes.",
        )

        partition_proportions = (
            partition[helpers.TARGET_COLUMN]
            .value_counts(normalize=True)
            .reindex(
                helpers.VALID_TARGET_VALUES,
                fill_value=0,
            )
        )

        deviation = float(
            (
                partition_proportions
                - overall_proportions
            ).abs().max()
        )

        class_deviations.append(deviation)

        require(
            deviation <= configuration["split"][
                "maximum_class_proportion_deviation"
            ],
            "Partition class deviation exceeds tolerance.",
        )

    train_lineage = pd.DataFrame({
        "Partition": "TRAIN",
        "Partition_Row_ID":
            np.arange(len(train), dtype=np.int64),
        "Cleaned_Row_ID": train_positions,
        "Source_Row_ID": train_source_ids.to_numpy(),
        "Feature_Group_ID": train_groups.to_numpy(),
        "Target":
            train[helpers.TARGET_COLUMN].to_numpy(),
    })

    test_lineage = pd.DataFrame({
        "Partition": "TEST",
        "Partition_Row_ID":
            np.arange(len(test), dtype=np.int64),
        "Cleaned_Row_ID": test_positions,
        "Source_Row_ID": test_source_ids.to_numpy(),
        "Feature_Group_ID": test_groups.to_numpy(),
        "Target":
            test[helpers.TARGET_COLUMN].to_numpy(),
    })

    lineage = pd.concat(
        [train_lineage, test_lineage],
        ignore_index=True,
    )

    reconstructed = pd.concat([
        train.assign(
            _Cleaned_Row_ID=train_positions
        ),
        test.assign(
            _Cleaned_Row_ID=test_positions
        ),
    ], ignore_index=True)

    reconstructed = (
        reconstructed
        .sort_values("_Cleaned_Row_ID")
        .drop(columns=["_Cleaned_Row_ID"])
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        reconstructed,
        cleaned,
        check_dtype=True,
        check_exact=True,
    )

    repeated_split = (
        helpers.create_preparation_partition_indices(
            target,
            feature_groups,
            configuration["split"],
        )
    )

    require(
        np.array_equal(
            train_positions,
            repeated_split["train_positions"],
        )
        and np.array_equal(
            test_positions,
            repeated_split["test_positions"],
        ),
        "Partition reproducibility validation failed.",
    )

    LOGGER.info(
        "Splitting completed: %s training, %s holdout",
        len(train),
        len(test),
    )

    return {
        "train_dataframe": train,
        "test_dataframe": test,
        "partition_lineage": lineage,
        "split_result": split_result,
        "isolation": isolation,
        "maximum_class_deviation_pp":
            max(class_deviations) * 100,
        "training_partition_fingerprint":
            helpers.calculate_preparation_partition_fingerprint(
                train_source_ids
            ),
        "test_partition_fingerprint":
            helpers.calculate_preparation_partition_fingerprint(
                test_source_ids
            ),
    }


def persist_dataset(dataframe, destination):
    """Persist and independently verify a prepared CSV dataset."""

    helpers.validate_preparation_schema(
        dataframe
    )

    dataframe.to_csv(
        destination,
        index=False,
        encoding="utf-8",
        float_format="%.17g",
        na_rep="",
        lineterminator="\n",
    )

    reloaded = (
        helpers.load_preparation_persisted_dataset(
            destination
        )
    )

    helpers.verify_preparation_dataset_roundtrip(
        dataframe,
        reloaded,
    )

    return {
        "relative_path": Path(destination).name,
        "rows": int(len(reloaded)),
        "columns": int(len(reloaded.columns)),
        "class_counts": {
            str(label): int(
                reloaded[helpers.TARGET_COLUMN]
                .eq(label)
                .sum()
            )
            for label in helpers.VALID_TARGET_VALUES
        },
        "missing_sensor_values": int(
            reloaded[helpers.FEATURE_COLUMNS]
            .isna()
            .sum()
            .sum()
        ),
        "sha256": sha256_file(destination),
        "size_bytes": int(
            Path(destination).stat().st_size
        ),
    }


def build_manifest(directory, filenames, source_checksum):
    """Build a portable manifest relative to the artifact directory."""

    directory = Path(directory)

    entries = []

    for filename in sorted(filenames):

        path = directory / filename

        require(
            path.is_file(),
            f"Required artifact missing: {filename}",
        )

        entries.append({
            "artifact_key": Path(filename).stem,
            "relative_path": filename,
            "sha256": sha256_file(path),
            "size_bytes": int(path.stat().st_size),
        })

    return {
        "manifest_version": "1.0.0",
        "manifest_type": "standalone-preparation-output",
        "checksum_algorithm": "sha256",
        "path_base": "artifact_directory",
        "source_dataset_sha256": source_checksum,
        "artifact_count": len(entries),
        "artifacts": entries,
    }


def verify_manifest(directory, manifest):
    """Verify manifest paths, sizes and checksums."""

    directory = Path(directory).resolve()

    entries = manifest["artifacts"]

    require(
        manifest["checksum_algorithm"] == "sha256",
        "Unsupported manifest checksum algorithm.",
    )

    require(
        len(entries) == manifest["artifact_count"],
        "Manifest artifact count mismatch.",
    )

    seen_paths = set()

    for entry in entries:

        relative_path = Path(
            entry["relative_path"]
        )

        require(
            not relative_path.is_absolute()
            and ".." not in relative_path.parts,
            "Unsafe artifact manifest path.",
        )

        require(
            relative_path.as_posix() not in seen_paths,
            "Duplicate artifact manifest path.",
        )

        seen_paths.add(
            relative_path.as_posix()
        )

        path = directory / relative_path

        require(
            not path.is_symlink()
            and path.resolve().is_relative_to(directory),
            "Unsafe manifest artifact.",
        )

        require(
            path.is_file(),
            f"Manifest artifact missing: {relative_path}",
        )

        require(
            sha256_file(path) == entry["sha256"],
            f"Manifest checksum mismatch: {relative_path}",
        )

        require(
            path.stat().st_size == entry["size_bytes"],
            f"Manifest size mismatch: {relative_path}",
        )

    return True


def publish_artifacts(staging_directory, output_directory):
    """
    Publish verified artifacts without overwriting existing files.

    Identical existing files are reused. Different existing files
    require an explicit new output directory or operator review.
    """

    staging_directory = Path(staging_directory)
    output_directory = Path(output_directory)

    files = sorted(
        path
        for path in staging_directory.iterdir()
        if path.is_file()
    )

    # Preflight every destination before publication.

    for source in files:

        destination = output_directory / source.name

        if destination.is_symlink():
            raise helpers.ArtifactIntegrityError(
                f"Unsafe destination: {destination.name}"
            )

        if destination.exists():

            if not destination.is_file():
                raise helpers.ArtifactIntegrityError(
                    f"Destination is not a file: {destination.name}"
                )

            if sha256_file(destination) != sha256_file(source):
                raise helpers.ArtifactIntegrityError(
                    f"Existing output conflict: {destination.name}. "
                    "Use a new output directory."
                )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Publish the manifest last. Its presence indicates that all
    # declared artifact files have been published.

    files.sort(
        key=lambda path: (
            path.name == "artifact_manifest.json",
            path.name,
        )
    )

    for source in files:

        destination = output_directory / source.name

        if destination.exists():
            continue

        temporary_path = None

        try:

            with tempfile.NamedTemporaryFile(
                dir=output_directory,
                prefix=".preparation-",
                delete=False,
            ) as temporary_file:

                temporary_path = Path(
                    temporary_file.name
                )

            shutil.copyfile(
                source,
                temporary_path,
            )

            require(
                sha256_file(temporary_path)
                == sha256_file(source),
                "Staged publication checksum mismatch.",
            )

            # Exclusive publication avoids silently replacing
            # a file created by another process.

            try:
                os.link(
                    temporary_path,
                    destination,
                )

            except FileExistsError:

                require(
                    destination.is_file()
                    and not destination.is_symlink()
                    and sha256_file(destination)
                    == sha256_file(source),
                    "Concurrent artifact publication conflict.",
                )

        finally:

            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()


def run_preparation(dataset_path, config_path, output_directory):
    """Execute the complete standalone preparation workflow."""

    dataset_path = resolve_repository_path(
        dataset_path
    )

    config_path = resolve_repository_path(
        config_path
    )

    output_directory = resolve_repository_path(
        output_directory
    )

    require(
        dataset_path.parent
        == (REPOSITORY_ROOT / "data").resolve(),
        "Source dataset must be loaded from repository data/.",
    )

    # Prevent preparation output from overwriting source code,
    # configuration or the registered dataset.

    artifacts_root = (
        REPOSITORY_ROOT / "artifacts"
    ).resolve()

    require(
        output_directory.is_relative_to(artifacts_root)
        and output_directory != artifacts_root,
        "Output directory must be below repository artifacts/.",
    )

    configuration = load_configuration(
        config_path
    )

    require(
        dataset_path.name
        == configuration["registered_dataset"]["filename"],
        "Unexpected registered dataset filename.",
    )

    source_checksum = sha256_file(
        dataset_path
    )

    config_checksum = sha256_file(
        config_path
    )

    source = load_registered_dataset(
        dataset_path,
        configuration,
    )

    cleaning_result = clean_dataset(
        source,
        configuration,
    )

    split_result = split_dataset(
        cleaning_result,
        configuration,
    )

    schema_path = (
        REPOSITORY_ROOT
        / "config/dataset_schema.json"
    )

    require(
        schema_path.is_file(),
        "Portable dataset schema is missing.",
    )

    schema_checksum = sha256_file(
        schema_path
    )

    with tempfile.TemporaryDirectory(
        prefix="predictive-maintenance-preparation-",
    ) as temporary_directory:

        staging = Path(temporary_directory)

        datasets = {
            "cleaned_dataset": (
                "engine_data_cleaned.csv",
                cleaning_result["cleaned_dataframe"],
            ),
            "train_dataset": (
                "train.csv",
                split_result["train_dataframe"],
            ),
            "test_dataset": (
                "test.csv",
                split_result["test_dataframe"],
            ),
        }

        dataset_details = {}

        for key, (filename, dataframe) in datasets.items():

            dataset_details[key] = persist_dataset(
                dataframe,
                staging / filename,
            )

        lineage = split_result[
            "partition_lineage"
        ]

        lineage.to_csv(
            staging / "partition_lineage.csv",
            index=False,
            lineterminator="\n",
        )

        cleaning_result["row_lineage"].to_csv(
            staging / "row_lineage.csv",
            index=False,
            lineterminator="\n",
        )

        pd.DataFrame(
            cleaning_result["numerical_diagnostics"]
        ).to_csv(
            staging / "cleaning_summary.csv",
            index=False,
            lineterminator="\n",
        )

        split_result["isolation"]["checks"].to_csv(
            staging / "partition_validation.csv",
            index=False,
            lineterminator="\n",
        )

        # Independently verify persisted lineage.

        reloaded_lineage = pd.read_csv(
            staging / "partition_lineage.csv",
            dtype={
                "Partition": "object",
                "Partition_Row_ID": "int64",
                "Cleaned_Row_ID": "int64",
                "Source_Row_ID": "int64",
                "Feature_Group_ID": "object",
                "Target": "int64",
            },
            keep_default_na=False,
        )

        pd.testing.assert_frame_equal(
            lineage,
            reloaded_lineage,
            check_dtype=True,
            check_exact=True,
        )

        for partition_name, filename, fingerprint_key in [
            (
                "TRAIN",
                "train.csv",
                "training_partition_fingerprint",
            ),
            (
                "TEST",
                "test.csv",
                "test_partition_fingerprint",
            ),
        ]:

            partition = (
                helpers.load_preparation_persisted_dataset(
                    staging / filename
                )
            )

            partition_lineage = (
                reloaded_lineage.loc[
                    reloaded_lineage["Partition"].eq(
                        partition_name
                    )
                ].reset_index(drop=True)
            )

            persisted_groups = (
                helpers.generate_preparation_feature_group_ids(
                    partition[helpers.FEATURE_COLUMNS]
                )
            )

            pd.testing.assert_series_equal(
                persisted_groups,
                partition_lineage["Feature_Group_ID"],
                check_exact=True,
            )

            require(
                np.array_equal(
                    partition[helpers.TARGET_COLUMN].to_numpy(),
                    partition_lineage["Target"].to_numpy(),
                ),
                "Persisted target lineage mismatch.",
            )

            require(
                helpers.calculate_preparation_partition_fingerprint(
                    partition_lineage["Source_Row_ID"]
                ) == split_result[fingerprint_key],
                "Persisted partition fingerprint mismatch.",
            )

        # Include portable configuration and schema in the output.

        shutil.copyfile(
            config_path,
            staging / "data_preparation_config.json",
        )

        shutil.copyfile(
            schema_path,
            staging / "dataset_schema.json",
        )

        require(
            sha256_file(
                staging / "data_preparation_config.json"
            ) == config_checksum,
            "Copied configuration checksum mismatch.",
        )

        require(
            sha256_file(
                staging / "dataset_schema.json"
            ) == schema_checksum,
            "Copied schema checksum mismatch.",
        )

        metadata = {
            "metadata_version": "1.0.0",
            "project_name": configuration.get(
                "project_name",
                "Predictive Maintenance",
            ),
            "phase": 4,
            "source_dataset": {
                "relative_path":
                    dataset_path.relative_to(
                        REPOSITORY_ROOT
                    ).as_posix(),
                "sha256": source_checksum,
                "original_rows": int(len(source)),
                "cleaned_rows": int(
                    len(cleaning_result["cleaned_dataframe"])
                ),
                "removed_duplicate_rows":
                    cleaning_result["removed_duplicate_rows"],
            },
            "schema": {
                "feature_columns":
                    helpers.FEATURE_COLUMNS,
                "target_column":
                    helpers.TARGET_COLUMN,
                "expected_columns":
                    helpers.EXPECTED_COLUMNS,
                "target_label_mapping": {
                    str(key): value
                    for key, value in (
                        helpers.TARGET_LABEL_MAPPING.items()
                    )
                },
                "sensor_dtype": "float64",
                "target_dtype": "int64",
            },
            "split": {
                "strategy":
                    split_result["split_result"]["strategy"],
                "random_seed":
                    int(configuration["split"]["random_seed"]),
                "requested_test_fraction":
                    float(configuration["split"]["test_fraction"]),
                "training_rows":
                    int(len(split_result["train_dataframe"])),
                "test_rows":
                    int(len(split_result["test_dataframe"])),
                "actual_training_fraction":
                    len(split_result["train_dataframe"])
                    / len(cleaning_result["cleaned_dataframe"]),
                "actual_test_fraction":
                    len(split_result["test_dataframe"])
                    / len(cleaning_result["cleaned_dataframe"]),
                "group_aware":
                    bool(
                        split_result["split_result"]["group_aware"]
                    ),
                "selected_candidate":
                    split_result["split_result"][
                        "selected_candidate"
                    ],
                "training_partition_fingerprint":
                    split_result["training_partition_fingerprint"],
                "test_partition_fingerprint":
                    split_result["test_partition_fingerprint"],
            },
            "datasets": dataset_details,
            "class_distribution": {
                "complete":
                    dataset_details["cleaned_dataset"][
                        "class_counts"
                    ],
                "training":
                    dataset_details["train_dataset"][
                        "class_counts"
                    ],
                "test":
                    dataset_details["test_dataset"][
                        "class_counts"
                    ],
                "maximum_class_deviation_pp":
                    split_result["maximum_class_deviation_pp"],
            },
            "validation": {
                "exact_numeric_roundtrip_verified": True,
                "partition_lineage_verified": True,
                "partition_reconstruction_verified": True,
                "partition_reproducibility_verified": True,
                "source_row_overlap_count":
                    split_result["isolation"][
                        "row_overlap_count"
                    ],
                "feature_group_overlap_count":
                    split_result["isolation"][
                        "feature_group_overlap_count"
                    ],
            },
            "configuration": {
                "relative_path":
                    "data_preparation_config.json",
                "sha256": config_checksum,
            },
            "lineage": {
                "relative_path": "partition_lineage.csv",
                "sha256": sha256_file(
                    staging / "partition_lineage.csv"
                ),
                "rows": int(len(lineage)),
            },
            "model_handoff":
                configuration["model_handoff"],
            "governance": {
                "learned_preprocessing_fitted": False,
                "resampling_performed": False,
                "model_training_performed": False,
                "equipment_level_independence_verified": False,
                "temporal_validation_available": False,
                "full_dataset_eda_already_performed": True,
                "external_validation_recommended": True,
            },
            "runtime": {
                "python_version":
                    platform.python_version(),
                "pandas_version":
                    pd.__version__,
                "numpy_version":
                    np.__version__,
                "scikit_learn_version":
                    version("scikit-learn"),
            },
        }

        # Keep artifact metadata deterministic.
        # Execution timestamps belong to the execution summary.

        write_json(
            staging / "split_metadata.json",
            metadata,
        )

        filenames = [
            path.name
            for path in staging.iterdir()
            if path.is_file()
        ]

        manifest = build_manifest(
            staging,
            filenames,
            source_checksum,
        )

        write_json(
            staging / "artifact_manifest.json",
            manifest,
        )

        verify_manifest(
            staging,
            manifest,
        )

        require(
            sha256_file(dataset_path) == source_checksum,
            "Original source dataset changed during execution.",
        )

        require(
            sha256_file(config_path) == config_checksum,
            "Preparation configuration changed during execution.",
        )

        publish_artifacts(
            staging,
            output_directory,
        )

        verify_manifest(
            output_directory,
            manifest,
        )

        require(
            sha256_file(
                output_directory / "artifact_manifest.json"
            )
            == sha256_file(
                staging / "artifact_manifest.json"
            ),
            "Published manifest checksum mismatch.",
        )

    return {
        "status": "SUCCESS",
        "original_rows": int(len(source)),
        "cleaned_rows": int(
            len(cleaning_result["cleaned_dataframe"])
        ),
        "training_rows": int(
            len(split_result["train_dataframe"])
        ),
        "test_rows": int(
            len(split_result["test_dataframe"])
        ),
        "feature_count": len(
            helpers.FEATURE_COLUMNS
        ),
        "strategy":
            split_result["split_result"]["strategy"],
        "removed_duplicate_rows":
            cleaning_result["removed_duplicate_rows"],
        "source_row_overlap_count":
            split_result["isolation"]["row_overlap_count"],
        "feature_group_overlap_count":
            split_result["isolation"]["feature_group_overlap_count"],
        "training_partition_fingerprint":
            split_result["training_partition_fingerprint"],
        "test_partition_fingerprint":
            split_result["test_partition_fingerprint"],
        "source_dataset_sha256": source_checksum,
        "preparation_config_sha256": config_checksum,
        "manifest_artifact_count": manifest["artifact_count"],
        "manifest_sha256": sha256_file(
            output_directory / "artifact_manifest.json"
        ),
        "output_directory":
            output_directory.relative_to(
                REPOSITORY_ROOT
            ).as_posix(),
        "exact_numeric_roundtrip_verified": True,
        "original_dataset_modified": False,
        "generated_at_utc": utc_timestamp(),
    }


def build_argument_parser():
    """Define the standalone command-line interface."""

    parser = argparse.ArgumentParser(
        description=(
            "Predictive Maintenance: deterministic, "
            "leakage-aware data preparation."
        )
    )

    parser.add_argument(
        "--dataset",
        default="data/engine_data.csv",
        help="Registered repository dataset path.",
    )

    parser.add_argument(
        "--config",
        default="config/data_preparation_config.json",
        help="Portable preparation configuration.",
    )

    parser.add_argument(
        "--output-dir",
        default="artifacts/standalone_preparation",
        help="Directory for verified preparation artifacts.",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON execution summary.",
    )

    return parser


def main(argv=None):
    """Execute CLI with structured error handling."""

    configure_logging()

    parser = build_argument_parser()

    arguments = parser.parse_args(argv)

    try:

        result = run_preparation(
            dataset_path=arguments.dataset,
            config_path=arguments.config,
            output_directory=arguments.output_dir,
        )

        LOGGER.info(
            "Standalone preparation completed successfully."
        )

        if arguments.json:
            print(
                json.dumps(
                    result,
                    indent=2,
                    allow_nan=False,
                )
            )
        else:
            print(
                "Preparation completed successfully."
            )
            print(
                f"Training rows: {result['training_rows']}"
            )
            print(
                f"Holdout rows: {result['test_rows']}"
            )
            print(
                f"Output: {result['output_directory']}"
            )

        return 0

    except (
        helpers.ProjectConfigurationError,
        helpers.DatasetValidationError,
        helpers.ArtifactIntegrityError,
        FileNotFoundError,
        ValueError,
        KeyError,
        AssertionError,
    ) as error:

        LOGGER.error(
            "%s: %s",
            type(error).__name__,
            error,
        )

        if arguments.json:
            print(json.dumps({
                "status": "FAILED",
                "error_type": type(error).__name__,
                "message": str(error),
                "exit_code": 2,
            }))

        return 2

    except Exception as error:

        LOGGER.exception(
            "Unexpected preparation execution failure."
        )

        if arguments.json:
            print(json.dumps({
                "status": "FAILED",
                "error_type": type(error).__name__,
                "message": str(error),
                "exit_code": 1,
            }))

        return 1


if __name__ == "__main__":
    sys.exit(main())
