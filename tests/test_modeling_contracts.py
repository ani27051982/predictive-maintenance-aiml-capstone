"""Contract and failure-path tests for src/modeling_helpers.py."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import modeling_helpers as mh
from src.modeling_helpers import ModelingError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = mh.read_json(ROOT / "config" / "modeling_experiment_plan.json")
FEATURES = CONFIG["feature_columns"]
MEMBERS = [
    "train.csv",
    "test.csv",
    "split_metadata.json",
    "dataset_schema.json",
    "data_preparation_config.json",
    "partition_lineage.csv",
    "artifact_manifest.json",
]


def frame(rows=8, seed=0):
    rng = np.random.default_rng(seed)
    features = pd.DataFrame(rng.normal(size=(rows, len(FEATURES))), columns=FEATURES)
    target = pd.Series(np.tile([0, 1], rows // 2), dtype="int64")
    return features, target


class FixedModel:
    """Fitted stand-in returning fixed probabilities."""

    def __init__(self, probabilities, classes=(0, 1)):
        self.classes_ = np.asarray(classes)
        self.probabilities = np.asarray(probabilities, dtype=float)

    def fit(self, X, y):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def predict_proba(self, X):
        return self.probabilities


# ---------------------------------------------------------------------------
# JSON, paths and manifests
# ---------------------------------------------------------------------------


def test_write_json_removes_partial_file_on_failure(tmp_path):
    with pytest.raises(ValueError):
        mh.write_json({"value": float("nan")}, tmp_path / "out.json")

    assert list(tmp_path.iterdir()) == []


def test_safe_child_rejects_symlink_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "link").symlink_to(tmp_path)

    assert mh.safe_child(root, "data.csv") == root / "data.csv"
    with pytest.raises(ModelingError, match="escapes allowed root"):
        mh.safe_child(root, "link/secret.txt")


def write_manifest(root, entries):
    return mh.write_json({"artifacts": entries}, root / "manifest.json")


def entry_for(path, relative=None):
    return {
        "relative_path": relative or path.name,
        "sha256": mh.sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def test_verify_manifest_failures(tmp_path):
    artifact = tmp_path / "a.csv"
    artifact.write_text("x,y\n1,2\n")

    ok = write_manifest(tmp_path, [entry_for(artifact)])
    assert mh.verify_manifest(ok, tmp_path)["artifacts"][0]["relative_path"] == "a.csv"

    duplicate = write_manifest(
        tmp_path, [entry_for(artifact), entry_for(artifact, "./a.csv")]
    )
    with pytest.raises(ModelingError, match="Duplicate manifest path"):
        mh.verify_manifest(duplicate, tmp_path)

    missing = write_manifest(
        tmp_path, [{"relative_path": "gone.csv", "sha256": "0", "size_bytes": 1}]
    )
    with pytest.raises(ModelingError, match="Missing artifact"):
        mh.verify_manifest(missing, tmp_path)

    wrong_size = write_manifest(tmp_path, [{**entry_for(artifact), "size_bytes": 1}])
    with pytest.raises(ModelingError, match="integrity failure"):
        mh.verify_manifest(wrong_size, tmp_path)

    empty = write_manifest(tmp_path, [])
    with pytest.raises(ModelingError, match="Empty artifact manifest"):
        mh.verify_manifest(empty, tmp_path)


# ---------------------------------------------------------------------------
# Archive extraction
# ---------------------------------------------------------------------------


def build_archive(path, contents=None, compression=zipfile.ZIP_STORED):
    contents = contents or {name: f"{name} payload\n" for name in MEMBERS}
    with zipfile.ZipFile(path, "w", compression) as archive:
        for name, payload in contents.items():
            archive.writestr(name, payload)
    return path


def test_extract_archive_rejects_existing_destination(tmp_path):
    archive = build_archive(tmp_path / "bundle.zip")
    (tmp_path / "out").mkdir()

    with pytest.raises(ModelingError, match="already exists"):
        mh.extract_prepared_archive(archive, tmp_path / "out")


def test_extract_archive_rejects_oversized_contents(tmp_path):
    contents = {name: "x" for name in MEMBERS}
    contents["train.csv"] = b"\0" * (100 * 1024 * 1024 + 1)
    archive = build_archive(tmp_path / "big.zip", contents, zipfile.ZIP_DEFLATED)

    with pytest.raises(ModelingError, match="size limit"):
        mh.extract_prepared_archive(archive, tmp_path / "out")


def test_extract_archive_rejects_empty_members(tmp_path):
    contents = {name: "x" for name in MEMBERS}
    contents["test.csv"] = ""
    archive = build_archive(tmp_path / "empty.zip", contents)

    with pytest.raises(ModelingError, match="Unsupported archive member"):
        mh.extract_prepared_archive(archive, tmp_path / "out")


def test_extract_archive_detects_corruption(tmp_path):
    archive = build_archive(tmp_path / "corrupt.zip")
    data = bytearray(archive.read_bytes())
    marker = data.index(b"train.csv payload")
    data[marker] ^= 0xFF
    archive.write_bytes(bytes(data))

    with pytest.raises(ModelingError, match="CRC verification failed"):
        mh.extract_prepared_archive(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# Feature and partition contracts
# ---------------------------------------------------------------------------


def test_validate_features_contract():
    features, _ = frame()

    validated = mh.validate_features(features.astype("float32"), CONFIG)
    assert validated.dtypes.eq("float64").all()

    with pytest.raises(ModelingError, match="must be a DataFrame"):
        mh.validate_features(features.to_numpy(), CONFIG)
    with pytest.raises(ModelingError, match="Feature matrix is empty"):
        mh.validate_features(features.iloc[:0], CONFIG)


def test_load_partition_contract(tmp_path):
    features, target = frame()
    path = tmp_path / "train.csv"
    features.assign(**{CONFIG["target_column"]: target}).to_csv(path, index=False)

    loaded, labels = mh.load_partition(path, CONFIG, mh.sha256_file(path))
    pd.testing.assert_frame_equal(loaded, features)
    assert labels.tolist() == target.tolist()

    with pytest.raises(ModelingError, match="checksum mismatch"):
        mh.load_partition(path, CONFIG, "0" * 64)

    reordered = tmp_path / "reordered.csv"
    features[FEATURES[::-1]].assign(Engine_Condition=target).to_csv(
        reordered, index=False
    )
    with pytest.raises(ModelingError, match="schema mismatch"):
        mh.load_partition(reordered, CONFIG, None)

    one_class = tmp_path / "one_class.csv"
    features.assign(Engine_Condition=0).to_csv(one_class, index=False)
    with pytest.raises(ModelingError, match="Both target classes"):
        mh.load_partition(one_class, CONFIG, None)


# ---------------------------------------------------------------------------
# Pipeline reconstruction
# ---------------------------------------------------------------------------


def legacy_config():
    """Configuration without portable step layouts (older notebook contract)."""
    config = json.loads(json.dumps(CONFIG))
    config.pop("pipeline_step_layouts")
    return config


def test_legacy_pipeline_layouts():
    config = legacy_config()

    scaled = mh.build_pipeline("logistic_regression", config)
    tree = mh.build_pipeline("decision_tree", config)
    bagging = mh.build_pipeline("bagging", config)

    assert [name for name, _ in scaled.steps] == ["imputer", "scaler", "model"]
    assert isinstance(scaled.named_steps["scaler"], StandardScaler)
    assert tree.named_steps["scaler"] == "passthrough"
    base = bagging.named_steps["model"].estimator
    assert type(base).__name__ == "DecisionTreeClassifier"


def test_build_pipeline_rejects_unknown_models_and_specs():
    with pytest.raises(ModelingError, match="Unsupported model: svm"):
        mh.build_pipeline("svm", CONFIG)

    config = json.loads(json.dumps(CONFIG))
    config["model_registry"]["bagging"]["base_estimator"] = "tree"
    with pytest.raises(ModelingError, match="base estimator specification"):
        mh.build_pipeline("bagging", config)


def with_preprocessing(model_id, preprocessing, layout=None):
    config = json.loads(json.dumps(CONFIG))
    config["preprocessing_parameters"][model_id] = preprocessing
    if layout is not None:
        config["pipeline_step_layouts"][model_id] = layout
    return config


def test_portable_preprocessing_decoding():
    config = with_preprocessing(
        "dummy_classifier",
        {
            "imputer": {
                "strategy": "constant",
                "fill_value": {"__modeling_float__": "-Infinity"},
                "missing_values": {"__modeling_float__": "NaN"},
            },
            "scaler": "passthrough",
        },
        layout=["imputer", "scaler", "model"],
    )

    pipeline = mh.build_pipeline("dummy_classifier", config)

    imputer = pipeline.named_steps["imputer"]
    assert imputer.fill_value == -np.inf
    assert np.isnan(imputer.missing_values)
    assert pipeline.named_steps["scaler"] == "passthrough"
    assert isinstance(pipeline.named_steps["model"], DummyClassifier)

    listed = with_preprocessing(
        "logistic_regression",
        {"imputer": {"missing_values": [{"__modeling_float__": "Infinity"}][0]}},
        layout=["imputer", "model"],
    )
    assert mh.build_pipeline("logistic_regression", listed).named_steps[
        "imputer"
    ].missing_values == np.inf


def test_portable_preprocessing_decodes_nested_lists(monkeypatch):
    captured = {}

    class RecordingImputer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def get_params(self, deep=True):
            return {}

        def fit(self, X, y=None):
            return self

        def transform(self, X):
            return X

    monkeypatch.setattr(mh, "SimpleImputer", RecordingImputer)
    config = with_preprocessing(
        "dummy_classifier",
        {"imputer": {"values": [1, {"__modeling_float__": "NaN"}, [2]]}},
        layout=["imputer", "model"],
    )

    mh.build_pipeline("dummy_classifier", config)

    assert captured["values"][0] == 1
    assert np.isnan(captured["values"][1])
    assert captured["values"][2] == [2]


@pytest.mark.parametrize(
    ("preprocessing", "match"),
    [
        (
            {"imputer": {"fill_value": {"__modeling_float__": "NaN", "x": 1}}},
            "Invalid encoded float marker",
        ),
        (
            {"imputer": {"fill_value": {"__modeling_float__": "Huge"}}},
            "Unknown float marker: Huge",
        ),
        ({"encoder": {}}, "Unsupported preprocessing step: encoder"),
    ],
)
def test_portable_preprocessing_errors(preprocessing, match):
    config = with_preprocessing("dummy_classifier", preprocessing)

    with pytest.raises(ModelingError, match=match):
        mh.build_pipeline("dummy_classifier", config)


# ---------------------------------------------------------------------------
# Probabilities, metrics and cross-validation
# ---------------------------------------------------------------------------


def test_positive_probabilities_contract():
    features, _ = frame(rows=2)

    reordered = FixedModel([[0.9, 0.1], [0.2, 0.8]], classes=(1, 0))
    np.testing.assert_allclose(mh.positive_probabilities(reordered, features), [0.9, 0.2])

    with pytest.raises(ModelingError, match="class contract"):
        mh.positive_probabilities(FixedModel([[1.0]] * 2, classes=(0,)), features)
    with pytest.raises(ModelingError, match="output shape"):
        mh.positive_probabilities(FixedModel([[0.5, 0.5]]), features)
    with pytest.raises(ModelingError, match="Invalid probability output"):
        mh.positive_probabilities(FixedModel([[0.5, 0.6], [0.5, 0.5]]), features)


def test_evaluate_binary_contract(monkeypatch):
    with pytest.raises(ModelingError, match="length mismatch"):
        mh.evaluate_binary([0, 1], [0], [0.1, 0.9])
    with pytest.raises(ModelingError, match="both target classes"):
        mh.evaluate_binary([1, 1], [1, 1], [0.8, 0.9])

    monkeypatch.setattr(mh, "log_loss", lambda *a, **k: float("inf"))
    with pytest.raises(ModelingError, match="Nonfinite evaluation metric"):
        mh.evaluate_binary([0, 1], [0, 1], [0.1, 0.9])


def test_group_aware_splits():
    features, target = frame(rows=12)
    config = {**CONFIG, "group_aware_cv_required": True, "cv_folds": 2}
    groups = np.repeat(np.arange(6), 2)

    splits = mh.create_cv_splits(features, target, config, groups)

    assert len(splits) == 2
    for train_index, test_index in splits:
        assert not set(groups[train_index]) & set(groups[test_index])

    with pytest.raises(ModelingError, match="requires group identifiers"):
        mh.create_cv_splits(features, target, config, None)


def test_cross_validation_guards():
    features, target = frame(rows=8)
    pipeline = Pipeline([("model", DummyClassifier())])

    overlapping = [(np.arange(6), np.arange(4, 8))]
    with pytest.raises(ModelingError, match="partition overlap"):
        mh.evaluate_configuration_cv(pipeline, features, target, overlapping, 0.5)

    sparse = features.copy()
    sparse.loc[:5, "Engine_RPM"] = np.nan
    split = [(np.arange(6), np.arange(6, 8))]
    with pytest.raises(ModelingError, match="Entirely missing training-fold"):
        mh.evaluate_configuration_cv(pipeline, sparse, target, split, 0.5)
