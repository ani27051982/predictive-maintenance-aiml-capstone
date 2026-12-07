"""Evaluate a trusted frozen model on verified holdout observations."""

import argparse
import json
import sys
import traceback
from pathlib import Path

import mlflow
import pandas as pd

from sklearn.metrics import classification_report

from .modeling_helpers import (
    ModelingError,
    read_json,
    write_json,
    sha256_file,
    verify_manifest,
    load_partition,
    load_trusted_model,
    positive_probabilities,
    classify,
    evaluate_binary,
)


def run_evaluation(args):

    config = read_json(args.config)

    prepared = Path(
        args.prepared_artifact
    ).resolve()

    model_directory = Path(
        args.model_dir
    ).resolve()

    output = Path(
        args.output_dir
    ).resolve()

    if output.exists() and any(output.iterdir()):
        raise ModelingError(
            "Evaluation output directory must be empty."
        )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    verify_manifest(
        prepared / "artifact_manifest.json",
        prepared
    )

    metadata = read_json(
        model_directory / "model_metadata.json"
    )

    # Support both notebook-persisted and
    # standalone-trained metadata contracts.

    expected_sha256 = metadata.get(
        "model_sha256"
    )

    if expected_sha256 is None:

        expected_sha256 = metadata[
            "model_artifact"
        ]["sha256"]

    model_path = (
        model_directory
        / "best_model.joblib"
    )

    model = load_trusted_model(
        model_path,
        expected_sha256
    )

    if metadata["feature_columns"] != (
        config["feature_columns"]
    ):
        raise ModelingError(
            "Model feature contract mismatch."
        )

    threshold = float(
        metadata["classification_threshold"]
    )

    if threshold != float(
        config["classification_threshold"]
    ):
        raise ModelingError(
            "Frozen threshold mismatch."
        )

    features, target = load_partition(
        prepared / "test.csv",
        config,
        config["expected_holdout_sha256"]
    )

    probabilities = positive_probabilities(
        model,
        features
    )

    predictions = classify(
        probabilities,
        threshold
    )

    evaluation = evaluate_binary(
        target,
        predictions,
        probabilities
    )

    report = classification_report(
        target,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Faulty"],
        output_dict=True,
        zero_division=0
    )

    prediction_table = pd.DataFrame({
        "Holdout_Row_ID":
            range(len(features)),

        "Actual_Class":
            target.to_numpy(),

        "Predicted_Class":
            predictions,

        "Faulty_Class_Probability":
            probabilities
    })

    prediction_table.to_csv(
        output / "holdout_predictions.csv",
        index=False
    )

    write_json(
        evaluation,
        output / "holdout_metrics.json"
    )

    write_json(
        report,
        output / "classification_report.json"
    )

    mlflow.set_tracking_uri(
        args.tracking_uri
    )

    mlflow.set_experiment(
        args.experiment_name
    )

    with mlflow.start_run(
        run_name="workflow-holdout-evaluation"
    ) as run:

        mlflow.set_tags({
            "model_id": metadata["model_id"],
            "experiment_stage": "HOLDOUT_EVALUATION",
            "model_refitted": "false",
            "threshold_changed": "false"
        })

        mlflow.log_metrics(
            evaluation["metrics"]
        )

        mlflow.log_artifact(
            str(output / "holdout_metrics.json")
        )

        mlflow.log_artifact(
            str(output / "classification_report.json")
        )

        evaluation_run_id = run.info.run_id

    if sha256_file(model_path) != expected_sha256:
        raise ModelingError(
            "Model artifact changed during evaluation."
        )

    result = {
        "status": "COMPLETED",

        "model_id":
            metadata["model_id"],

        "model_sha256":
            expected_sha256,

        "holdout_rows":
            len(features),

        "classification_threshold":
            threshold,

        "metrics":
            evaluation["metrics"],

        "confusion_matrix":
            evaluation["confusion_matrix"],

        "mlflow_run_id":
            evaluation_run_id,

        "model_refitted": False,

        "threshold_changed": False
    }

    write_json(
        result,
        output / "evaluation_metadata.json"
    )

    return result


def main():

    parser = argparse.ArgumentParser(
        description="Predictive maintenance model evaluation"
    )

    parser.add_argument(
        "--prepared-artifact",
        required=True
    )

    parser.add_argument(
        "--model-dir",
        required=True
    )

    parser.add_argument(
        "--config",
        required=True
    )

    parser.add_argument(
        "--output-dir",
        required=True
    )

    parser.add_argument(
        "--tracking-uri",
        required=True
    )

    parser.add_argument(
        "--experiment-name",
        default="predictive-maintenance-interim-workflow"
    )

    args = parser.parse_args()

    try:

        result = run_evaluation(args)

        print(
            json.dumps(
                result,
                indent=2,
                allow_nan=False
            )
        )

        return 0

    except Exception as error:

        print(
            json.dumps({
                "status": "FAILED",
                "error": str(error)
            }),
            file=sys.stderr
        )

        traceback.print_exc()

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
