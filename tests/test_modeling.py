"""Automated interim modeling regression tests."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.modeling_helpers import (
    ModelingError,
    sha256_file,
    read_json,
    write_json,
    safe_child,
    verify_manifest,
    extract_prepared_archive,
    validate_features,
    load_partition,
    build_pipeline,
    classify,
    evaluate_binary,
    create_cv_splits,
    positive_probabilities,
    load_trusted_model,
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG = read_json(
    ROOT / "config" / "modeling_experiment_plan.json"
)


@pytest.fixture
def sample_data():

    rng = np.random.default_rng(42)

    values = rng.normal(
        size=(60, len(CONFIG["feature_columns"]))
    )

    features = pd.DataFrame(
        values,
        columns=CONFIG["feature_columns"]
    )

    target = pd.Series(
        np.tile([0, 1], 30),
        dtype="int64"
    )

    return features, target


def test_manifest_integrity():

    manifest = verify_manifest(
        ROOT / "models" / "model_manifest.json",
        ROOT
    )

    assert len(manifest["artifacts"]) == 7


def test_threshold_boundary():

    predictions = classify(
        [0.0, 0.49, 0.50, 1.0],
        0.50
    )

    assert predictions.tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize(
    "values",
    [
        [-0.1, 0.5],
        [0.5, 1.1],
        [np.nan, 0.5],
        [np.inf, 0.5]
    ]
)
def test_invalid_probabilities(values):

    with pytest.raises(ModelingError):
        classify(values, 0.50)


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 0.0, 1.0, 1.1, np.nan]
)
def test_invalid_threshold(threshold):

    with pytest.raises(ModelingError):
        classify([0.5], threshold)


def test_path_traversal(tmp_path):

    with pytest.raises(ModelingError):
        safe_child(tmp_path, "../outside")


def test_absolute_path_rejected(tmp_path):

    with pytest.raises(ModelingError):
        safe_child(tmp_path, "/outside")


def test_json_roundtrip(tmp_path):

    payload = {
        "model": "random_forest",
        "threshold": 0.5
    }

    path = write_json(
        payload,
        tmp_path / "test.json"
    )

    assert read_json(path) == payload


def test_feature_order(sample_data):

    features, _ = sample_data

    with pytest.raises(ModelingError):

        validate_features(
            features[
                list(reversed(features.columns))
            ],
            CONFIG
        )


def test_missing_feature(sample_data):

    features, _ = sample_data

    with pytest.raises(ModelingError):

        validate_features(
            features.iloc[:, :-1],
            CONFIG
        )


def test_infinite_feature(sample_data):

    features, _ = sample_data

    features.iloc[0, 0] = np.inf

    with pytest.raises(ModelingError):

        validate_features(
            features,
            CONFIG
        )


def test_missing_value_allowed(sample_data):

    features, _ = sample_data

    features.iloc[0, 0] = np.nan

    result = validate_features(
        features,
        CONFIG
    )

    assert result.isna().sum().sum() == 1


def test_binary_metrics():

    result = evaluate_binary(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [0.1, 0.8, 0.2, 0.9]
    )

    assert len(result["metrics"]) == 17

    assert result["metrics"]["accuracy"] == 0.5

    assert result["metrics"]["f1_macro"] == 0.5

    assert result["confusion_matrix"] == [
        [1, 1],
        [1, 1]
    ]


def test_perfect_classification():

    result = evaluate_binary(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0.0, 0.0, 1.0, 1.0]
    )

    assert result["metrics"]["accuracy"] == 1.0

    assert result["metrics"]["f1_macro"] == 1.0

    assert result["metrics"]["roc_auc"] == 1.0


def test_cv_partition_isolation(sample_data):

    features, target = sample_data

    config = dict(CONFIG)

    config["group_aware_cv_required"] = False

    splits = create_cv_splits(
        features,
        target,
        config
    )

    validation_indices = []

    for train_indices, test_indices in splits:

        assert not np.intersect1d(
            train_indices,
            test_indices
        ).size

        validation_indices.extend(
            test_indices.tolist()
        )

    assert sorted(validation_indices) == list(
        range(len(features))
    )


@pytest.mark.parametrize(
    "model_id",
    list(CONFIG["model_registry"])
)
def test_default_pipeline_reconstruction(model_id):

    pipeline = build_pipeline(
        model_id,
        CONFIG
    )

    assert [
        name
        for name, _ in pipeline.steps
    ] == CONFIG["pipeline_step_layouts"][model_id]

    clone(pipeline)

    with pytest.raises(NotFittedError):
        check_is_fitted(pipeline)


@pytest.mark.parametrize(
    "model_id",
    CONFIG["candidate_model_ids"]
)
def test_all_tuned_parameters(model_id):

    for trial in CONFIG["approved_trials"][model_id]:

        pipeline = build_pipeline(
            model_id,
            CONFIG,
            trial["parameters"]
        )

        actual = pipeline.get_params(deep=True)

        for name, expected in trial["parameters"].items():

            assert actual[name] == expected

        clone(pipeline)

@pytest.mark.parametrize(
    "model_id",
    list(CONFIG["model_registry"])
)
def test_imputer_missing_value_marker(model_id):

    pipeline = build_pipeline(
        model_id,
        CONFIG
    )

    imputer = pipeline.named_steps["imputer"]

    assert np.isnan(
        imputer.get_params(
            deep=False
        )["missing_values"]
    )


def test_model_checksum_rejection():

    with pytest.raises(ModelingError):

        load_trusted_model(
            ROOT / "models" / "best_model.joblib",
            "0" * 64
        )


def test_archive_unexpected_members(tmp_path):

    archive_path = tmp_path / "invalid.zip"

    with zipfile.ZipFile(
        archive_path,
        "w"
    ) as archive:

        archive.writestr(
            "../outside.csv",
            "invalid"
        )

    with pytest.raises(ModelingError):

        extract_prepared_archive(
            archive_path,
            tmp_path / "extracted"
        )


def test_tampered_manifest(tmp_path):

    artifact = tmp_path / "artifact.txt"

    artifact.write_text(
        "original",
        encoding="utf-8"
    )

    manifest = {
        "artifacts": [{
            "relative_path": "artifact.txt",
            "sha256": sha256_file(artifact),
            "size_bytes": artifact.stat().st_size
        }]
    }

    manifest_path = write_json(
        manifest,
        tmp_path / "manifest.json"
    )

    artifact.write_text(
        "modified",
        encoding="utf-8"
    )

    with pytest.raises(ModelingError):

        verify_manifest(
            manifest_path,
            tmp_path
        )


def test_training_only_model_prediction():

    metadata = read_json(
        ROOT / "models" / "model_metadata.json"
    )

    model = load_trusted_model(
        ROOT / "models" / "best_model.joblib",
        metadata["model_artifact"]["sha256"]
    )

    probe = pd.read_csv(
        ROOT / "tests" / "training_probe.csv",
        float_precision="round_trip"
    )

    expected = probe.pop(
        "Expected_Faulty_Probability"
    ).to_numpy()

    features = validate_features(
        probe,
        CONFIG
    )

    actual = positive_probabilities(
        model,
        features
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-10,
        atol=1e-12
    )
