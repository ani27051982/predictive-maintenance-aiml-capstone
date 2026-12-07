"""
Automated regression tests for predictive maintenance preparation.

Author: Animesh Kumar Dubey
Institution: Great Learning

Execute:
    python -m pytest tests/test_data_preparation.py -v
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import preparation_helpers as helpers
from src import data_preparation as preparation


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def preparation_configuration():
    """Initialize portable configuration before each test."""

    configuration = preparation.load_configuration(
        REPOSITORY_ROOT
        / "config/data_preparation_config.json"
    )

    return configuration


@pytest.fixture
def synthetic_dataset():
    """Create a balanced dataset with unique sensor vectors."""

    positions = np.arange(40, dtype=np.float64)

    dataframe = pd.DataFrame({
        feature: positions + (index + 1) * 0.125
        for index, feature in enumerate(
            helpers.FEATURE_COLUMNS
        )
    })

    dataframe[helpers.TARGET_COLUMN] = pd.Series(
        [0, 1] * 20,
        dtype="int64",
    )

    return dataframe


def test_valid_configuration(preparation_configuration):

    assert len(helpers.FEATURE_COLUMNS) == 6
    assert set(helpers.VALID_TARGET_VALUES) == {0, 1}

    assert np.isclose(
        preparation_configuration["split"]["training_fraction"]
        + preparation_configuration["split"]["test_fraction"],
        1.0,
    )


def test_valid_schema(synthetic_dataset):

    helpers.validate_preparation_schema(
        synthetic_dataset
    )


def test_missing_feature_rejected(synthetic_dataset):

    invalid = synthetic_dataset.drop(
        columns=[helpers.FEATURE_COLUMNS[0]]
    )

    with pytest.raises(helpers.DatasetValidationError):
        helpers.validate_preparation_schema(invalid)


def test_unexpected_feature_rejected(synthetic_dataset):

    invalid = synthetic_dataset.assign(
        Unexpected_Feature=1.0
    )

    with pytest.raises(helpers.DatasetValidationError):
        helpers.validate_preparation_schema(invalid)


def test_numeric_normalization():

    values = pd.Series(
        [1.25, "2.5", "invalid", np.inf, -np.inf, None, True],
        dtype="object",
    )

    normalized, diagnostics = (
        helpers.normalize_preparation_sensor_series(
            values
        )
    )

    assert normalized.dtype == np.dtype("float64")
    assert normalized.iloc[0] == 1.25
    assert normalized.iloc[1] == 2.5
    assert normalized.iloc[2:].isna().all()


def test_valid_target_normalization():

    normalized = helpers.normalize_preparation_target(
        pd.Series([0, 1, "0", "1"])
    )

    assert normalized.tolist() == [0, 1, 0, 1]
    assert normalized.dtype == np.dtype("int64")


@pytest.mark.parametrize(
    "invalid_target",
    [
        [0, 2],
        [0, None],
        [0, 0.5],
        [0, "invalid"],
        [0, np.inf],
    ],
)
def test_invalid_target_rejected(invalid_target):

    with pytest.raises(helpers.DatasetValidationError):

        helpers.normalize_preparation_target(
            pd.Series(invalid_target)
        )


def test_feature_fingerprints_reproducible(
    synthetic_dataset,
):

    features = synthetic_dataset[
        helpers.FEATURE_COLUMNS
    ]

    first = helpers.generate_preparation_feature_group_ids(
        features
    )

    second = helpers.generate_preparation_feature_group_ids(
        features.copy(deep=True)
    )

    pd.testing.assert_series_equal(first, second)

    assert first.is_unique


def test_identical_vectors_share_fingerprint(
    synthetic_dataset,
):

    features = pd.concat([
        synthetic_dataset[helpers.FEATURE_COLUMNS],
        synthetic_dataset[helpers.FEATURE_COLUMNS].iloc[[0]],
    ], ignore_index=True)

    groups = helpers.generate_preparation_feature_group_ids(
        features
    )

    assert groups.iloc[0] == groups.iloc[-1]


def test_redundant_duplicate_detection(
    synthetic_dataset,
):

    duplicated = pd.concat([
        synthetic_dataset,
        synthetic_dataset.iloc[[0]],
    ], ignore_index=True)

    result = helpers.analyze_preparation_duplicate_groups(
        duplicated
    )

    assert result["redundant_duplicate_rows"] == 1
    assert result["conflicting_label_groups"] == 0


def test_conflicting_label_detection(
    synthetic_dataset,
):

    conflicting_row = synthetic_dataset.iloc[[0]].copy()

    conflicting_row[helpers.TARGET_COLUMN] = 1

    conflicting = pd.concat([
        synthetic_dataset,
        conflicting_row,
    ], ignore_index=True)

    result = helpers.analyze_preparation_duplicate_groups(
        conflicting
    )

    assert result["conflicting_label_groups"] == 1


def test_deterministic_duplicate_remediation(
    synthetic_dataset,
    preparation_configuration,
):

    duplicated = pd.concat([
        synthetic_dataset,
        synthetic_dataset.iloc[[0]],
    ], ignore_index=True)

    result = preparation.clean_dataset(
        duplicated,
        preparation_configuration,
    )

    assert result["removed_duplicate_rows"] == 1

    pd.testing.assert_frame_equal(
        result["cleaned_dataframe"],
        synthetic_dataset,
        check_exact=True,
    )


def test_conflicting_labels_block_cleaning(
    synthetic_dataset,
    preparation_configuration,
):

    conflicting_row = synthetic_dataset.iloc[[0]].copy()

    conflicting_row[helpers.TARGET_COLUMN] = 1

    conflicting = pd.concat([
        synthetic_dataset,
        conflicting_row,
    ], ignore_index=True)

    with pytest.raises(helpers.DatasetValidationError):

        preparation.clean_dataset(
            conflicting,
            preparation_configuration,
        )


def test_cleaning_does_not_mutate_source(
    synthetic_dataset,
    preparation_configuration,
):

    snapshot = synthetic_dataset.copy(deep=True)

    preparation.clean_dataset(
        synthetic_dataset,
        preparation_configuration,
    )

    pd.testing.assert_frame_equal(
        synthetic_dataset,
        snapshot,
        check_exact=True,
    )


def test_entirely_missing_feature_rejected(
    synthetic_dataset,
    preparation_configuration,
):

    invalid = synthetic_dataset.copy(deep=True)

    invalid[helpers.FEATURE_COLUMNS[0]] = np.nan

    with pytest.raises(helpers.DatasetValidationError):

        preparation.clean_dataset(
            invalid,
            preparation_configuration,
        )


def test_stratified_split(
    synthetic_dataset,
    preparation_configuration,
):

    target = synthetic_dataset[
        helpers.TARGET_COLUMN
    ]

    groups = helpers.generate_preparation_feature_group_ids(
        synthetic_dataset[helpers.FEATURE_COLUMNS]
    )

    result = helpers.create_preparation_partition_indices(
        target,
        groups,
        preparation_configuration["split"],
    )

    assert result["strategy"] == "STRATIFIED_RANDOM_HOLDOUT"
    assert len(result["train_positions"]) == 32
    assert len(result["test_positions"]) == 8

    assert not set(
        result["train_positions"]
    ).intersection(
        result["test_positions"]
    )


def test_stratified_split_reproducibility(
    synthetic_dataset,
    preparation_configuration,
):

    target = synthetic_dataset[
        helpers.TARGET_COLUMN
    ]

    groups = helpers.generate_preparation_feature_group_ids(
        synthetic_dataset[helpers.FEATURE_COLUMNS]
    )

    first = helpers.create_preparation_partition_indices(
        target,
        groups,
        preparation_configuration["split"],
    )

    second = helpers.create_preparation_partition_indices(
        target,
        groups,
        preparation_configuration["split"],
    )

    assert np.array_equal(
        first["train_positions"],
        second["train_positions"],
    )

    assert np.array_equal(
        first["test_positions"],
        second["test_positions"],
    )


def test_group_aware_partition_isolation(
    preparation_configuration,
):

    target = pd.Series(
        np.repeat([0, 1] * 20, 2),
        dtype="int64",
    )

    groups = pd.Series(
        np.repeat(
            [f"GROUP-{index}" for index in range(40)],
            2,
        ),
        dtype="object",
    )

    result = helpers.create_preparation_partition_indices(
        target,
        groups,
        preparation_configuration["split"],
    )

    assert (
        result["strategy"]
        == "STRATIFIED_GROUP_AWARE_HOLDOUT"
    )

    assert not set(
        groups.iloc[result["train_positions"]]
    ).intersection(
        set(groups.iloc[result["test_positions"]])
    )


def test_single_class_split_rejected(
    preparation_configuration,
):

    target = pd.Series([0] * 40)

    groups = pd.Series(
        [f"G-{index}" for index in range(40)]
    )

    with pytest.raises(helpers.DatasetValidationError):

        helpers.create_preparation_partition_indices(
            target,
            groups,
            preparation_configuration["split"],
        )


def test_complete_partition_reconstruction(
    synthetic_dataset,
    preparation_configuration,
):

    cleaned = preparation.clean_dataset(
        synthetic_dataset,
        preparation_configuration,
    )

    result = preparation.split_dataset(
        cleaned,
        preparation_configuration,
    )

    assert result["isolation"]["passed"]

    assert (
        len(result["train_dataframe"])
        + len(result["test_dataframe"])
        == len(synthetic_dataset)
    )

    assert result["isolation"]["row_overlap_count"] == 0

    assert (
        result["isolation"]["feature_group_overlap_count"]
        == 0
    )


def test_csv_roundtrip_precision(
    synthetic_dataset,
    tmp_path,
):

    dataframe = synthetic_dataset.copy(deep=True)

    dataframe.loc[
        0,
        helpers.FEATURE_COLUMNS[0],
    ] = 3.123456789012345

    dataframe.loc[
        1,
        helpers.FEATURE_COLUMNS[1],
    ] = np.nan

    destination = tmp_path / "prepared.csv"

    preparation.persist_dataset(
        dataframe,
        destination,
    )

    reloaded = helpers.load_preparation_persisted_dataset(
        destination
    )

    pd.testing.assert_frame_equal(
        dataframe,
        reloaded,
        check_exact=True,
    )


def test_partition_fingerprint_order_sensitive():

    first = helpers.calculate_preparation_partition_fingerprint(
        [1, 2, 3]
    )

    second = helpers.calculate_preparation_partition_fingerprint(
        [3, 2, 1]
    )

    assert first != second


def test_duplicate_source_identifiers_rejected():

    with pytest.raises(helpers.DatasetValidationError):

        helpers.calculate_preparation_partition_fingerprint(
            [1, 1, 2]
        )


def test_manifest_verification(tmp_path):

    artifact = tmp_path / "sample.txt"

    artifact.write_text(
        "Verified artifact",
        encoding="utf-8",
    )

    manifest = preparation.build_manifest(
        tmp_path,
        ["sample.txt"],
        "0" * 64,
    )

    assert preparation.verify_manifest(
        tmp_path,
        manifest,
    )


def test_manifest_detects_modified_artifact(tmp_path):

    artifact = tmp_path / "sample.txt"

    artifact.write_text(
        "Original content",
        encoding="utf-8",
    )

    manifest = preparation.build_manifest(
        tmp_path,
        ["sample.txt"],
        "0" * 64,
    )

    artifact.write_text(
        "Modified content",
        encoding="utf-8",
    )

    with pytest.raises(helpers.DatasetValidationError):

        preparation.verify_manifest(
            tmp_path,
            manifest,
        )


def test_manifest_rejects_path_traversal(tmp_path):

    manifest = {
        "checksum_algorithm": "sha256",
        "artifact_count": 1,
        "artifacts": [{
            "artifact_key": "unsafe",
            "relative_path": "../unsafe.txt",
            "sha256": "0" * 64,
            "size_bytes": 0,
        }],
    }

    with pytest.raises(helpers.DatasetValidationError):

        preparation.verify_manifest(
            tmp_path,
            manifest,
        )


def test_manifest_rejects_duplicate_entries(tmp_path):

    artifact = tmp_path / "sample.txt"

    artifact.write_text(
        "Sample",
        encoding="utf-8",
    )

    manifest = preparation.build_manifest(
        tmp_path,
        ["sample.txt"],
        "0" * 64,
    )

    manifest["artifacts"].append(
        dict(manifest["artifacts"][0])
    )

    manifest["artifact_count"] = 2

    with pytest.raises(helpers.DatasetValidationError):

        preparation.verify_manifest(
            tmp_path,
            manifest,
        )


def test_repository_path_traversal_rejected():

    with pytest.raises(helpers.ProjectConfigurationError):

        preparation.resolve_repository_path(
            "../outside_repository"
        )


def test_publication_preserves_conflicting_files(tmp_path):

    staging = tmp_path / "staging"
    destination = tmp_path / "destination"

    staging.mkdir()
    destination.mkdir()

    (staging / "sample.txt").write_text(
        "New content",
        encoding="utf-8",
    )

    existing = destination / "sample.txt"

    existing.write_text(
        "Existing content",
        encoding="utf-8",
    )

    with pytest.raises(helpers.ArtifactIntegrityError):

        preparation.publish_artifacts(
            staging,
            destination,
        )

    assert existing.read_text(
        encoding="utf-8"
    ) == "Existing content"


def test_publication_reuses_identical_files(tmp_path):

    staging = tmp_path / "staging"
    destination = tmp_path / "destination"

    staging.mkdir()
    destination.mkdir()

    for directory in [staging, destination]:

        (directory / "sample.txt").write_text(
            "Identical content",
            encoding="utf-8",
        )

    preparation.publish_artifacts(
        staging,
        destination,
    )

    assert (
        destination / "sample.txt"
    ).read_text(
        encoding="utf-8"
    ) == "Identical content"
