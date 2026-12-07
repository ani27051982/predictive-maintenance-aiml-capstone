"""Standalone training-only model experimentation workflow."""

import argparse
import json
import sys
import traceback
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from .modeling_helpers import (
    ModelingError,
    read_json,
    write_json,
    sha256_file,
    verify_manifest,
    extract_prepared_archive,
    load_partition,
    build_pipeline,
    create_cv_splits,
    evaluate_configuration_cv,
    positive_probabilities,
    classify,
    evaluate_binary,
)


def run_training(args):

    config = read_json(args.config)

    output = Path(args.output_dir).resolve()

    if output.exists() and any(output.iterdir()):
        raise ModelingError(
            "Training output directory must be empty."
        )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    prepared = Path(args.prepared_artifact).resolve()

    if prepared.is_file():

        prepared = extract_prepared_archive(
            prepared,
            output / "prepared_input"
        )

    else:

        verify_manifest(
            prepared / "artifact_manifest.json",
            prepared
        )

    # Only training observations are loaded for
    # experimentation and final model fitting.

    features, target = load_partition(
        prepared / "train.csv",
        config,
        config["expected_training_sha256"]
    )

    if features.isna().all().any():
        raise ModelingError(
            "Entirely missing training feature."
        )

    groups = None

    if config["group_aware_cv_required"]:

        lineage = pd.read_csv(
            prepared / "partition_lineage.csv"
        )

        training_lineage = lineage.loc[
            lineage["Partition"].eq("TRAIN")
        ].sort_values(
            "Partition_Row_ID"
        )

        if len(training_lineage) != len(features):
            raise ModelingError(
                "Training lineage row count mismatch."
            )

        groups = training_lineage[
            "Feature_Group_ID"
        ].to_numpy()

    splits = create_cv_splits(
        features,
        target,
        config,
        groups
    )

    mlflow.set_tracking_uri(
        args.tracking_uri
    )

    mlflow.set_experiment(
        args.experiment_name
    )

    mlflow.autolog(disable=True)

    results = []
    fold_tables = []

    configurations = []

    # Reference baselines and default candidates.

    for model_id in (
        config["baseline_model_ids"]
        + config["candidate_model_ids"]
    ):

        configurations.append({
            "model_id": model_id,
            "configuration_source": "DEFAULT",
            "trial_id": f"{model_id}-default",
            "parameters": {}
        })

    # Execute the deterministic approved randomized
    # trial plan rather than resampling new parameters.

    for model_id in config["candidate_model_ids"]:

        for trial in config[
            "approved_trials"
        ][model_id]:

            configurations.append({
                "model_id": model_id,
                "configuration_source": "TUNED",
                "trial_id": trial["trial_id"],
                "parameters": trial["parameters"]
            })

    for configuration in configurations:

        model_id = configuration["model_id"]

        trial_id = configuration["trial_id"]

        pipeline = build_pipeline(
            model_id,
            config,
            configuration["parameters"]
        )

        with mlflow.start_run(
            run_name=f"workflow-{trial_id}"
        ) as run:

            mlflow.set_tags({
                "model_id": model_id,

                "configuration_source":
                    configuration[
                        "configuration_source"
                    ],

                "trial_id": trial_id,

                "holdout_used": "false"
            })

            # Record explicit configuration identity for every run.
            # Default configurations have no tuned overrides,
            # but must still contain scalar parameter evidence.

            configuration_identity = {
                "pm_model_id": str(model_id),

                "pm_trial_id": str(trial_id),

                "pm_configuration_source": str(
                    configuration["configuration_source"]
                ),

                "pm_configuration_id": str(
                    config["configuration_ids"][trial_id]
                )
            }

            mlflow.log_params(configuration_identity)

            # Preserve the original tuned parameter keys and values.

            mlflow.log_params({
                key: str(value)

                for key, value in (
                    configuration["parameters"].items()
                )
            })

            # Log effective scalar pipeline parameters separately.
            # Complex estimator objects remain in the existing
            # complete_pipeline_parameters.json artifact.

            effective_scalar_parameters = {}

            for parameter_name, parameter_value in (
                pipeline.get_params(deep=True).items()
            ):

                if (
                    parameter_value is None

                    or isinstance(
                        parameter_value,
                        (str, int, float, bool)
                    )
                ):

                    parameter_text = str(parameter_value)

                    if len(parameter_text) <= 500:

                        effective_scalar_parameters[
                            f"effective.{parameter_name}"
                        ] = parameter_text

            mlflow.log_params(
                effective_scalar_parameters
            )

            full_parameters = {
                key: str(value)
                for key, value in pipeline.get_params(
                    deep=True
                ).items()
            }

            mlflow.log_dict(
                full_parameters,
                "complete_pipeline_parameters.json"
            )

            summary, folds = (
                evaluate_configuration_cv(
                    pipeline,
                    features,
                    target,
                    splits,
                    config["classification_threshold"]
                )
            )

            mlflow.log_metrics(summary)

            mlflow.log_dict(
                configuration,
                "configuration.json"
            )

            for row in folds.itertuples(index=False):

                mlflow.log_metric(
                    f"fold_{row.partition}_{row.metric}",
                    float(row.value),
                    step=int(row.fold)
                )

            results.append({
                **configuration,
                **summary,
                "mlflow_run_id": run.info.run_id
            })

            folds["trial_id"] = trial_id

            fold_tables.append(folds)

        print(
            f"Completed configuration: {trial_id}",
            flush=True
        )

    results_df = pd.DataFrame(results)

    eligible = results_df.loc[
        results_df["model_id"].isin(
            config["candidate_model_ids"]
        )
    ].copy()

    policy = config["selection_policy"]

    eligible["configuration_id"] = eligible[
        "trial_id"
    ].map(
        config["configuration_ids"]
    )

    if eligible["configuration_id"].isna().any():
        raise ModelingError(
            "Missing verified configuration fingerprint."
        )

    ranking_columns = policy["ranking_columns"]
    ranking_ascending = policy["ranking_ascending"]

    default_candidates = eligible.loc[
        eligible["configuration_source"].eq("DEFAULT")
    ]

    tuned_candidates = eligible.loc[
        eligible["configuration_source"].eq("TUNED")
    ].sort_values(
        by=ranking_columns,
        ascending=ranking_ascending,
        kind="stable"
    ).drop_duplicates(
        subset=["model_id"],
        keep="first"
    )

    selection_pool = pd.concat(
        [default_candidates, tuned_candidates],
        ignore_index=True
    )

    ranked = selection_pool.sort_values(
        by=ranking_columns,
        ascending=ranking_ascending,
        kind="stable"
    )

    selected = ranked.iloc[0].to_dict()

    model = build_pipeline(
        selected["model_id"],
        config,
        selected["parameters"]
    )

    with mlflow.start_run(
        run_name="workflow-final-training"
    ) as final_run:

        mlflow.set_tags({
            "model_id": selected["model_id"],
            "experiment_stage": "FINAL_TRAINING",
            "holdout_used": "false"
        })

        mlflow.log_dict(
            selected,
            "selected_configuration.json"
        )

        model.fit(
            features,
            target
        )

        probabilities = positive_probabilities(
            model,
            features
        )

        predictions = classify(
            probabilities,
            config["classification_threshold"]
        )

        diagnostics = evaluate_binary(
            target,
            predictions,
            probabilities
        )

        mlflow.log_metrics({
            f"train_{key}": value

            for key, value in (
                diagnostics["metrics"].items()
            )
        })

        model_path = output / "best_model.joblib"

        joblib.dump(
            model,
            model_path,
            compress=3
        )

        metadata = {
            "model_id": selected["model_id"],

            "selected_configuration": selected,

            "classification_threshold":
                config["classification_threshold"],

            "feature_columns":
                config["feature_columns"],

            "training_rows":
                len(features),

            "training_sha256":
                sha256_file(
                    prepared / "train.csv"
                ),

            "model_sha256":
                sha256_file(model_path),

            "final_training_run_id":
                final_run.info.run_id,

            "training_diagnostics":
                diagnostics["metrics"],

            "holdout_used_for_training": False,

            "holdout_evaluation_pending": True
        }

        write_json(
            metadata,
            output / "model_metadata.json"
        )

        mlflow.log_artifact(
            str(model_path),
            artifact_path="model"
        )

        mlflow.log_artifact(
            str(output / "model_metadata.json"),
            artifact_path="model"
        )

    # JSON preserves typed hyperparameter values.

    write_json(
        {"configurations": results},
        output / "experiment_results.json"
    )

    results_df.assign(
        parameters=results_df["parameters"].map(
            lambda value: json.dumps(
                value,
                sort_keys=True
            )
        )
    ).to_csv(
        output / "experiment_results.csv",
        index=False
    )

    pd.concat(
        fold_tables,
        ignore_index=True
    ).to_csv(
        output / "fold_metrics.csv",
        index=False
    )

    write_json(
        selected,
        output / "selected_configuration.json"
    )

    return {
        "status": "COMPLETED",
        "configurations_evaluated": len(results),
        "cv_fits": len(results) * config["cv_folds"],
        "selected_model": selected["model_id"],
        "selected_cv_macro_f1":
            selected["mean_test_f1_macro"],
        "model_sha256": metadata["model_sha256"],
        "holdout_used_for_selection": False
    }


def main():

    parser = argparse.ArgumentParser(
        description="Predictive maintenance model training"
    )

    parser.add_argument(
        "--prepared-artifact",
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

        result = run_training(args)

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
