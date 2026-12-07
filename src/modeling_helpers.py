"""Portable modeling helpers for the interim capstone workflow."""

import hashlib
import inspect
import json
import os
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedGroupKFold,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    confusion_matrix,
)
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier


class ModelingError(RuntimeError):
    """Portable modeling contract violation."""


MODEL_CLASSES = {
    "dummy_classifier": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "bagging": BaggingClassifier,
    "random_forest": RandomForestClassifier,
    "adaboost": AdaBoostClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "xgboost": XGBClassifier,
}


def sha256_file(path):
    """Calculate SHA-256 without loading the entire file into memory."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):
    with Path(path).open(
        "r",
        encoding="utf-8"
    ) as handle:
        return json.load(handle)


def write_json(payload, path):
    """Atomically publish strict JSON."""

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False
        ) as handle:

            temporary_path = Path(handle.name)

            json.dump(
                payload,
                handle,
                indent=2,
                sort_keys=True,
                allow_nan=False
            )

        os.replace(
            temporary_path,
            path
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

    return path


def safe_child(root, relative_path):
    """Reject absolute paths and directory traversal."""

    root = Path(root).resolve()
    relative_path = Path(relative_path)

    if (
        relative_path.is_absolute()
        or ".." in relative_path.parts
    ):
        raise ModelingError(
            "Unsafe relative path."
        )

    path = (
        root / relative_path
    ).resolve()

    if not path.is_relative_to(root):
        raise ModelingError(
            "Path escapes allowed root."
        )

    return path


def verify_manifest(manifest_path, root):
    """Verify artifact checksums and byte sizes."""

    manifest = read_json(manifest_path)

    seen = set()

    for entry in manifest["artifacts"]:

        path = safe_child(
            root,
            entry["relative_path"]
        )

        if path in seen:
            raise ModelingError(
                "Duplicate manifest path."
            )

        seen.add(path)

        if not path.is_file():
            raise ModelingError(
                f"Missing artifact: {path}"
            )

        if (
            path.stat().st_size
            != entry["size_bytes"]

            or sha256_file(path)
            != entry["sha256"]
        ):
            raise ModelingError(
                f"Artifact integrity failure: {path}"
            )

    if not seen:
        raise ModelingError(
            "Empty artifact manifest."
        )

    return manifest


def extract_prepared_archive(archive_path, destination):
    """Extract only the approved preparation package members."""

    destination = Path(destination).resolve()

    required = {
        "train.csv",
        "test.csv",
        "split_metadata.json",
        "dataset_schema.json",
        "data_preparation_config.json",
        "partition_lineage.csv",
        "artifact_manifest.json",
    }

    if destination.exists():
        raise ModelingError(
            "Extraction directory already exists."
        )

    with zipfile.ZipFile(archive_path) as archive:

        members = archive.infolist()
        names = [item.filename for item in members]

        if (
            set(names) != required
            or len(names) != len(required)
        ):
            raise ModelingError(
                "Unexpected archive members."
            )

        if sum(
            item.file_size
            for item in members
        ) > 100 * 1024 * 1024:
            raise ModelingError(
                "Archive exceeds extraction size limit."
            )

        for item in members:

            safe_child(
                destination,
                item.filename
            )

            mode = (
                item.external_attr >> 16
            ) & 0o170000

            if (
                item.is_dir()
                or mode == 0o120000
                or item.flag_bits & 1
                or item.file_size == 0
            ):
                raise ModelingError(
                    "Unsupported archive member."
                )

        if archive.testzip() is not None:
            raise ModelingError(
                "Archive CRC verification failed."
            )

        destination.mkdir(
            parents=True,
            exist_ok=False
        )

        for item in members:

            target = safe_child(
                destination,
                item.filename
            )

            with target.open("xb") as handle:
                handle.write(
                    archive.read(item)
                )

    verify_manifest(
        destination / "artifact_manifest.json",
        destination
    )

    return destination


def validate_features(features, config):
    """Enforce the canonical numeric feature contract."""

    expected = config["feature_columns"]

    if not isinstance(features, pd.DataFrame):
        raise ModelingError(
            "Features must be a DataFrame."
        )

    if list(features.columns) != expected:
        raise ModelingError(
            "Unexpected feature columns or order."
        )

    if features.empty:
        raise ModelingError(
            "Feature matrix is empty."
        )

    result = features.astype(
        "float64"
    ).copy()

    if np.isinf(
        result.to_numpy()
    ).any():
        raise ModelingError(
            "Infinite feature values are not allowed."
        )

    return result


def load_partition(path, config, expected_sha256=None):
    """Load a verified prepared dataset partition."""

    path = Path(path)

    if expected_sha256 is not None:

        if sha256_file(path) != expected_sha256:
            raise ModelingError(
                f"Partition checksum mismatch: {path}"
            )

    expected_columns = (
        config["feature_columns"]
        + [config["target_column"]]
    )

    dtypes = {
        feature: "float64"
        for feature in config["feature_columns"]
    }

    dtypes[config["target_column"]] = "int64"

    dataframe = pd.read_csv(
        path,
        dtype=dtypes,
        float_precision="round_trip"
    )

    if list(dataframe.columns) != expected_columns:
        raise ModelingError(
            "Prepared dataset schema mismatch."
        )

    features = validate_features(
        dataframe[config["feature_columns"]],
        config
    )

    target = dataframe[
        config["target_column"]
    ].copy()

    if set(target.unique()) != {0, 1}:
        raise ModelingError(
            "Both target classes must be present."
        )

    return features, target


def build_pipeline(model_id, config, overrides=None):
    """Reconstruct a fresh leakage-safe model pipeline."""

    if model_id not in MODEL_CLASSES:
        raise ModelingError(
            f"Unsupported model: {model_id}"
        )

    specification = config[
        "model_registry"
    ][model_id]

    parameters = dict(
        specification["parameters"]
    )

    estimator_class = MODEL_CLASSES[model_id]

    base_specification = specification.get(
        "base_estimator"
    )

    if base_specification:

        # Cell 71 must verify this portable base-estimator
        # representation against the actual registry.

        if not isinstance(
            base_specification,
            dict
        ):
            raise ModelingError(
                "Unsupported base estimator specification."
            )

        base_parameters = dict(
            base_specification.get(
                "parameters",
                {}
            )
        )

        base_estimator = DecisionTreeClassifier(
            **base_parameters
        )

        signature = inspect.signature(
            estimator_class
        )

        argument = (
            "estimator"
            if "estimator" in signature.parameters
            else "base_estimator"
        )

        parameters.pop("estimator", None)
        parameters.pop("base_estimator", None)

        parameters[argument] = base_estimator

    estimator = estimator_class(
        **parameters
    )

    steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "scaler",
            StandardScaler()
            if specification["requires_scaling"]
            else "passthrough"
        ),
        (
            "model",
            estimator
        )
    ]

    if "pipeline_step_layouts" in config:

        def decode_portable_parameters(value):
            """Restore explicitly encoded JSON float markers."""

            if isinstance(value, dict):

                if "__modeling_float__" in value:

                    if len(value) != 1:
                        raise ModelingError(
                            "Invalid encoded float marker."
                        )

                    marker = value["__modeling_float__"]

                    mapping = {
                        "NaN": np.nan,
                        "Infinity": np.inf,
                        "-Infinity": -np.inf
                    }

                    if marker not in mapping:
                        raise ModelingError(
                            f"Unknown float marker: {marker}"
                        )

                    return mapping[marker]

                return {
                    key: decode_portable_parameters(item)

                    for key, item in value.items()
                }

            if isinstance(value, list):

                return [
                    decode_portable_parameters(item)

                    for item in value
                ]

            return value

        layout = config["pipeline_step_layouts"][model_id]

        preprocessing = config[
            "preprocessing_parameters"
        ][model_id]

        components = {
            "model": estimator
        }

        for name, parameters in preprocessing.items():

            if isinstance(parameters, str):

                components[name] = parameters

            elif name == "imputer":

                decoded_parameters = (
                    decode_portable_parameters(
                        parameters
                    )
                )

                components[name] = SimpleImputer(
                    **decoded_parameters
                )

            elif name == "scaler":

                decoded_parameters = (
                    decode_portable_parameters(
                        parameters
                    )
                )

                components[name] = StandardScaler(
                    **decoded_parameters
                )

            else:

                raise ModelingError(
                    f"Unsupported preprocessing step: {name}"
                )

        steps = [
            (name, components[name])
            for name in layout
        ]

    pipeline = Pipeline(steps)

    if overrides:
        pipeline.set_params(**overrides)

    return pipeline


def positive_probabilities(model, features):
    """Return validated probabilities for faulty class 1."""

    check_is_fitted(model)

    classes = np.asarray(
        model.classes_
    )

    positions = np.flatnonzero(
        classes == 1
    )

    if len(positions) != 1:
        raise ModelingError(
            "Invalid fitted class contract."
        )

    probabilities = np.asarray(
        model.predict_proba(features),
        dtype=np.float64
    )

    if probabilities.shape != (
        len(features),
        len(classes)
    ):
        raise ModelingError(
            "Invalid probability output shape."
        )

    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-6
        )
    ):
        raise ModelingError(
            "Invalid probability output."
        )

    return probabilities[
        :,
        positions[0]
    ]


def classify(probabilities, threshold):
    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if (
        probabilities.ndim != 1
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ModelingError(
            "Invalid classification probabilities."
        )

    if not (
        np.isfinite(threshold)
        and 0 < threshold < 1
    ):
        raise ModelingError(
            "Invalid classification threshold."
        )

    return (
        probabilities >= threshold
    ).astype("int64")


def evaluate_binary(target, predictions, probabilities):
    """Calculate the complete 17-metric evaluation contract."""

    target = np.asarray(target)
    predictions = np.asarray(predictions)
    probabilities = np.asarray(probabilities)

    if not (
        len(target)
        == len(predictions)
        == len(probabilities)
    ):
        raise ModelingError(
            "Evaluation input length mismatch."
        )

    if set(np.unique(target)) != {0, 1}:
        raise ModelingError(
            "Evaluation requires both target classes."
        )

    metrics = {
        "accuracy":
            accuracy_score(target, predictions),

        "balanced_accuracy":
            balanced_accuracy_score(
                target, predictions
            ),

        "precision_macro":
            precision_score(
                target, predictions,
                average="macro",
                zero_division=0
            ),

        "recall_macro":
            recall_score(
                target, predictions,
                average="macro",
                zero_division=0
            ),

        "f1_macro":
            f1_score(
                target, predictions,
                average="macro",
                zero_division=0
            ),

        "f1_weighted":
            f1_score(
                target, predictions,
                average="weighted",
                zero_division=0
            ),

        "faulty_precision":
            precision_score(
                target, predictions,
                pos_label=1,
                zero_division=0
            ),

        "faulty_recall":
            recall_score(
                target, predictions,
                pos_label=1,
                zero_division=0
            ),

        "faulty_f1":
            f1_score(
                target, predictions,
                pos_label=1,
                zero_division=0
            ),

        "normal_precision":
            precision_score(
                target, predictions,
                pos_label=0,
                zero_division=0
            ),

        "normal_recall":
            recall_score(
                target, predictions,
                pos_label=0,
                zero_division=0
            ),

        "normal_f1":
            f1_score(
                target, predictions,
                pos_label=0,
                zero_division=0
            ),

        "roc_auc":
            roc_auc_score(
                target, probabilities
            ),

        "average_precision":
            average_precision_score(
                target, probabilities
            ),

        "brier_score":
            brier_score_loss(
                target, probabilities
            ),

        "log_loss":
            log_loss(
                target,
                probabilities,
                labels=[0, 1]
            ),

        "matthews_corrcoef":
            matthews_corrcoef(
                target, predictions
            )
    }

    metrics = {
        key: float(value)
        for key, value in metrics.items()
    }

    if not all(
        np.isfinite(value)
        for value in metrics.values()
    ):
        raise ModelingError(
            "Nonfinite evaluation metric."
        )

    return {
        "metrics": metrics,

        "confusion_matrix":
            confusion_matrix(
                target,
                predictions,
                labels=[0, 1]
            ).tolist()
    }


def create_cv_splits(features, target, config, groups=None):
    """Create training-only cross-validation folds."""

    if config["group_aware_cv_required"]:

        if groups is None:
            raise ModelingError(
                "Group-aware CV requires group identifiers."
            )

        splitter = StratifiedGroupKFold(
            n_splits=config["cv_folds"],
            shuffle=True,
            random_state=config["random_seed"]
        )

        return list(
            splitter.split(
                features,
                target,
                groups
            )
        )

    splitter = StratifiedKFold(
        n_splits=config["cv_folds"],
        shuffle=True,
        random_state=config["random_seed"]
    )

    return list(
        splitter.split(
            features,
            target
        )
    )


def evaluate_configuration_cv(
    pipeline,
    features,
    target,
    splits,
    threshold
):
    """Evaluate one configuration without accessing holdout data."""

    fold_records = []

    for fold_number, (
        train_indices,
        validation_indices
    ) in enumerate(splits, start=1):

        if np.intersect1d(
            train_indices,
            validation_indices
        ).size:
            raise ModelingError(
                "Cross-validation partition overlap."
            )

        estimator = clone(pipeline)

        fold_train = features.iloc[
            train_indices
        ]

        if fold_train.isna().all().any():
            raise ModelingError(
                "Entirely missing training-fold feature."
            )

        estimator.fit(
            fold_train,
            target.iloc[train_indices]
        )

        for partition, indices in [
            ("train", train_indices),
            ("test", validation_indices)
        ]:

            probabilities = positive_probabilities(
                estimator,
                features.iloc[indices]
            )

            predictions = classify(
                probabilities,
                threshold
            )

            evaluation = evaluate_binary(
                target.iloc[indices],
                predictions,
                probabilities
            )

            for metric, value in (
                evaluation["metrics"].items()
            ):

                fold_records.append({
                    "fold": fold_number,
                    "partition": partition,
                    "metric": metric,
                    "value": value
                })

    fold_df = pd.DataFrame(
        fold_records
    )

    summary = {}

    for (partition, metric), group in (
        fold_df.groupby(
            ["partition", "metric"]
        )
    ):

        values = group["value"].to_numpy()

        summary[
            f"mean_{partition}_{metric}"
        ] = float(values.mean())

        summary[
            f"std_{partition}_{metric}"
        ] = float(values.std(ddof=0))

    return summary, fold_df


def load_trusted_model(model_path, expected_sha256):
    """Load only a trusted project-generated model."""

    if sha256_file(model_path) != expected_sha256:
        raise ModelingError(
            "Serialized model checksum mismatch."
        )

    model = joblib.load(model_path)

    check_is_fitted(model)

    return model
