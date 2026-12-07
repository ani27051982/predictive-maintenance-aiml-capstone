"""Standalone dataset registration and validation.

Predictive Maintenance AIML Capstone Project.

Execute from the project root:

    python -m src.data_registration

Optional arguments:

    python -m src.data_registration --help

Exit codes:
    0: Successful validation, including non-blocking findings.
    1: Dataset validation or integrity failure.
    2: Configuration, file-system or execution failure.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    PROJECT_ROOT,
    PROJECT_NAME,
    PROJECT_VERSION,
    RAW_DATA_PATH,
    VALIDATION_DIR,
    DATASET_CONFIG,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TARGET_LABEL_MAPPING,
    VALID_TARGET_VALUES,
    REGISTERED_DATASET_CHECKSUM,
    ProjectConfigurationError
)

from .utils import (
    ProjectError,
    ProjectFileError,
    DatasetValidationError,
    ArtifactIntegrityError,
    configure_logging,
    utc_timestamp,
    validate_safe_path,
    validate_file_exists,
    ensure_directory,
    calculate_file_checksum,
    verify_file_checksum,
    load_csv_dataset,
    validate_dataset,
    analyze_numeric_column,
    calculate_class_distribution,
    save_json_artifact,
    save_csv_artifact
)


# ==========================================================================
# MODULE CONSTANTS
# ==========================================================================

EXIT_SUCCESS = 0
EXIT_VALIDATION_FAILURE = 1
EXIT_EXECUTION_FAILURE = 2

DEFAULT_OUTPUT_DIR = (
    VALIDATION_DIR / "standalone_registration"
)

REPORT_FILENAMES = {
    "registration_summary": "registration_summary.json",
    "dataset_overview": "dataset_overview.csv",
    "schema_validation": "schema_validation.csv",
    "column_mapping": "column_mapping.csv",
    "data_quality_summary": "data_quality_summary.csv",
    "class_distribution": "class_distribution.csv",
    "descriptive_statistics": "descriptive_statistics.csv",
    "duplicate_summary": "duplicate_summary.csv",
    "repeated_feature_groups": "repeated_feature_groups.csv",
    "conflicting_label_groups": "conflicting_label_groups.csv",
    "validation_checks": "validation_checks.csv",
    "artifact_manifest": "artifact_manifest.json"
}


# ==========================================================================
# DATASET REGISTRATION SERVICE
# ==========================================================================

def register_dataset(
    dataset_path: str | Path = RAW_DATA_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    verify_registered_checksum: bool = True
) -> dict[str, Any]:
    """Validate and register a dataset without modifying it.

    The function returns a structured registration summary.

    Blocking validation failures raise DatasetValidationError
    or ArtifactIntegrityError.

    Statistical anomalies, partial sensor missingness and
    duplicate observations are documented as findings.
    """

    started = time.perf_counter()

    logger = configure_logging()

    dataset_path = validate_safe_path(
        dataset_path,
        PROJECT_ROOT
    )

    output_dir = validate_safe_path(
        output_dir,
        VALIDATION_DIR
    )

    validate_file_exists(dataset_path)

    ensure_directory(
        output_dir,
        PROJECT_ROOT
    )

    # Reject output paths that would overwrite the input
    # dataset or escape the dedicated output directory.

    output_paths = {
        key: validate_safe_path(
            output_dir / filename,
            output_dir
        )
        for key, filename in REPORT_FILENAMES.items()
    }

    if dataset_path in output_paths.values():

        raise ProjectFileError(
            "An output artifact would overwrite the input dataset."
        )

    # Remove only the previous completion manifest.
    # A failed run must not retain a stale success marker.

    output_paths["artifact_manifest"].unlink(
        missing_ok=True
    )

    warnings_list = []

    checks = []

    logger.info(
        "Dataset registration started: %s",
        dataset_path.name
    )

    initial_checksum = calculate_file_checksum(
        dataset_path
    )

    try:

        # ------------------------------------------------------------------
        # 1. Dataset integrity verification
        # ------------------------------------------------------------------

        if verify_registered_checksum:

            verify_file_checksum(
                dataset_path,
                REGISTERED_DATASET_CHECKSUM
            )

            checksum_status = "PASSED"

        else:

            checksum_status = "NOT EVALUATED"

            warnings_list.append(
                "Registered dataset checksum verification "
                "was explicitly disabled."
            )

        checks.append({
            "Validation": "Registered dataset checksum",
            "Status": checksum_status,
            "Blocking": bool(verify_registered_checksum)
        })

        # ------------------------------------------------------------------
        # 2. Load the original dataset
        # ------------------------------------------------------------------

        dataframe = load_csv_dataset(
            dataset_path
        )

        original_rows, original_columns = (
            dataframe.shape
        )

        original_headers = list(
            dataframe.columns
        )

        checks.append({
            "Validation": "Non-empty CSV dataset",
            "Status": "PASSED",
            "Blocking": True
        })

        logger.info(
            "Dataset loaded: %s rows, %s columns.",
            original_rows,
            original_columns
        )

        # ------------------------------------------------------------------
        # 3. Reuse centralized dataset validation
        # ------------------------------------------------------------------

        validation = validate_dataset(
            dataframe
        )

        schema_result = validation["schema"]

        schema_report = pd.DataFrame([{
            "Expected Columns": json.dumps(
                EXPECTED_COLUMNS
            ),
            "Actual Columns": json.dumps(
                schema_result["actual_columns"]
            ),
            "Missing Columns": json.dumps(
                schema_result["missing_columns"]
            ),
            "Unexpected Columns": json.dumps(
                schema_result["unexpected_columns"]
            ),
            "Duplicate Columns": json.dumps(
                schema_result["duplicate_columns"]
            ),
            "Status": (
                "PASSED"
                if schema_result["valid"]
                else "FAILED"
            )
        }])

        save_csv_artifact(
            schema_report,
            output_paths["schema_validation"],
            allowed_root=output_dir,
            overwrite=True
        )

        checks.append({
            "Validation": "Expected dataset schema",
            "Status": (
                "PASSED"
                if schema_result["valid"]
                else "FAILED"
            ),
            "Blocking": True
        })

        if not validation["valid"]:

            raise DatasetValidationError(
                "; ".join(
                    validation.get(
                        "errors",
                        ["Dataset validation failed."]
                    )
                )
            )

        canonical = validation[
            "canonical_dataframe"
        ]

        target_validation = validation[
            "target"
        ]

        quality_summary = validation[
            "quality_summary"
        ]

        warnings_list.extend(
            validation.get("warnings", [])
        )

        checks.extend([
            {
                "Validation": "Binary target integrity",
                "Status": "PASSED",
                "Blocking": True
            },
            {
                "Validation": "Both target classes available",
                "Status": "PASSED",
                "Blocking": True
            },
            {
                "Validation": "Finite values available per feature",
                "Status": "PASSED",
                "Blocking": True
            }
        ])

        # ------------------------------------------------------------------
        # 4. Generate column mapping report
        # ------------------------------------------------------------------

        column_mapping = pd.DataFrame([
            {
                "Original Column": original_name,
                "Canonical Column": canonical_name,
                "Renamed": original_name != canonical_name
            }
            for original_name, canonical_name
            in validation["column_mapping"].items()
        ])

        # ------------------------------------------------------------------
        # 5. Generate numerical diagnostic copy
        # ------------------------------------------------------------------
        # No original sensor measurements are changed.
        # Unusable values are represented as missing only
        # within this independent diagnostic DataFrame.
        # ------------------------------------------------------------------

        numeric_features = pd.DataFrame(
            index=canonical.index
        )

        for feature in FEATURE_COLUMNS:

            diagnostics = analyze_numeric_column(
                canonical[feature]
            )

            numeric_features[feature] = (
                diagnostics["numeric_series"]
                .where(diagnostics["finite_mask"])
                .astype(float)
            )

        numeric_target = pd.to_numeric(
            canonical[TARGET_COLUMN],
            errors="raise"
        ).astype("int64")

        finite_mask = numeric_features.notna()

        total_sensor_values = (
            original_rows * len(FEATURE_COLUMNS)
        )

        finite_sensor_values = int(
            finite_mask.sum().sum()
        )

        unusable_sensor_values = (
            total_sensor_values
            - finite_sensor_values
        )

        complete_finite_rows = int(
            finite_mask.all(axis=1).sum()
        )

        missing_sensor_values = int(
            quality_summary["Missing Values"].sum()
        )

        # ------------------------------------------------------------------
        # 6. Generate descriptive statistics
        # ------------------------------------------------------------------

        descriptive_statistics = (
            numeric_features.describe(
                percentiles=[
                    0.01,
                    0.05,
                    0.25,
                    0.50,
                    0.75,
                    0.95,
                    0.99
                ]
            )
            .T
            .rename_axis("Feature")
            .reset_index()
        )

        descriptive_statistics["Variance"] = (
            numeric_features.var(ddof=1).to_numpy()
        )

        descriptive_statistics["Skewness"] = (
            numeric_features.skew().to_numpy()
        )

        descriptive_statistics["Excess Kurtosis"] = (
            numeric_features.kurt().to_numpy()
        )

        descriptive_statistics["Unique Values"] = (
            numeric_features.nunique().to_numpy()
        )

        descriptive_statistics["IQR"] = (
            descriptive_statistics["75%"]
            - descriptive_statistics["25%"]
        )

        constant_features = (
            numeric_features.nunique()
            .loc[lambda values: values.eq(1)]
            .index.tolist()
        )

        if constant_features:

            warnings_list.append(
                f"Constant sensor features: "
                f"{constant_features}"
            )

        # ------------------------------------------------------------------
        # 7. Target class distribution
        # ------------------------------------------------------------------

        class_distribution = (
            calculate_class_distribution(canonical)
        )

        class_counts = {
            int(key): int(value)
            for key, value
            in target_validation["class_counts"].items()
        }

        class_imbalance_ratio = (
            max(class_counts.values())
            / min(class_counts.values())
        )

        # ------------------------------------------------------------------
        # 8. Duplicate and conflicting label analysis
        # ------------------------------------------------------------------

        redundant_duplicate_rows = int(
            canonical.duplicated(
                keep="first"
            ).sum()
        )

        exact_duplicate_members = int(
            canonical.duplicated(
                keep=False
            ).sum()
        )

        feature_group_ids = (
            numeric_features.groupby(
                FEATURE_COLUMNS,
                dropna=False,
                sort=False
            )
            .ngroup()
            .astype("int64")
        )

        feature_group_membership = pd.DataFrame({
            "Feature_Group_ID": feature_group_ids,
            TARGET_COLUMN: numeric_target,
            "All_Features_Finite": finite_mask.all(axis=1)
        })

        feature_group_statistics = (
            feature_group_membership
            .groupby(
                "Feature_Group_ID",
                sort=False
            )
            .agg(
                Group_Size=(TARGET_COLUMN, "size"),
                Distinct_Target_Labels=(
                    TARGET_COLUMN,
                    "nunique"
                ),
                All_Features_Finite=(
                    "All_Features_Finite",
                    "all"
                )
            )
            .reset_index()
        )

        repeated_feature_groups = (
            feature_group_statistics.loc[
                feature_group_statistics[
                    "Group_Size"
                ].gt(1)
            ].copy()
        )

        conflicting_label_groups = (
            repeated_feature_groups.loc[
                repeated_feature_groups[
                    "Distinct_Target_Labels"
                ].gt(1)
            ].copy()
        )

        repeated_feature_rows = int(
            repeated_feature_groups[
                "Group_Size"
            ].sum()
        )

        conflicting_label_rows = int(
            conflicting_label_groups[
                "Group_Size"
            ].sum()
        )

        if not repeated_feature_groups.empty:

            warnings_list.append(
                f"{len(repeated_feature_groups)} repeated "
                "feature groups require leakage review."
            )

        if not conflicting_label_groups.empty:

            warnings_list.append(
                f"{len(conflicting_label_groups)} conflicting "
                "target groups require investigation."
            )

        duplicate_summary = pd.DataFrame([
            {
                "Metric": "Exact duplicate members",
                "Value": exact_duplicate_members
            },
            {
                "Metric": "Redundant exact duplicates",
                "Value": redundant_duplicate_rows
            },
            {
                "Metric": "Unique feature groups",
                "Value": int(feature_group_ids.nunique())
            },
            {
                "Metric": "Repeated feature groups",
                "Value": len(repeated_feature_groups)
            },
            {
                "Metric": "Repeated feature rows",
                "Value": repeated_feature_rows
            },
            {
                "Metric": "Conflicting target groups",
                "Value": len(conflicting_label_groups)
            },
            {
                "Metric": "Conflicting target rows",
                "Value": conflicting_label_rows
            }
        ])

        # ------------------------------------------------------------------
        # 9. Technical consistency checks
        # ------------------------------------------------------------------

        consistency_checks = {

            "Expected canonical column order": (
                list(canonical.columns)
                == EXPECTED_COLUMNS
            ),

            "Original observation count preserved": (
                len(canonical) == original_rows
            ),

            "Target class counts reconcile": (
                sum(class_counts.values())
                == original_rows
            ),

            "Sensor counts reconcile": (
                finite_sensor_values
                + unusable_sensor_values
                == total_sensor_values
            ),

            "Utility diagnostic counts reconcile": (
                int(
                    quality_summary[
                        "Unusable Values"
                    ].sum()
                )
                == unusable_sensor_values
            ),

            "Feature group counts reconcile": (
                int(
                    feature_group_statistics[
                        "Group_Size"
                    ].sum()
                )
                == original_rows
            ),

            "Target excluded from numerical features": (
                TARGET_COLUMN not in numeric_features.columns
            ),

            "Original column names preserved": (
                list(dataframe.columns)
                == original_headers
            )
        }

        for name, passed in consistency_checks.items():

            checks.append({
                "Validation": name,
                "Status": "PASSED" if passed else "FAILED",
                "Blocking": True
            })

        failed_checks = [
            name
            for name, passed in consistency_checks.items()
            if not passed
        ]

        if failed_checks:

            raise DatasetValidationError(
                "Consistency checks failed: "
                + ", ".join(failed_checks)
            )

        # ------------------------------------------------------------------
        # 10. Dataset overview
        # ------------------------------------------------------------------

        dataset_overview = pd.DataFrame([
            {
                "Metric": "Dataset Filename",
                "Value": dataset_path.name
            },
            {
                "Metric": "Total Observations",
                "Value": original_rows
            },
            {
                "Metric": "Total Columns",
                "Value": original_columns
            },
            {
                "Metric": "Numerical Features",
                "Value": len(FEATURE_COLUMNS)
            },
            {
                "Metric": "Target Column",
                "Value": TARGET_COLUMN
            },
            {
                "Metric": "Missing Sensor Values",
                "Value": missing_sensor_values
            },
            {
                "Metric": "Unusable Sensor Values",
                "Value": unusable_sensor_values
            },
            {
                "Metric": "Complete Finite Observations",
                "Value": complete_finite_rows
            },
            {
                "Metric": "Class Imbalance Ratio",
                "Value": class_imbalance_ratio
            },
            {
                "Metric": "Redundant Duplicate Rows",
                "Value": redundant_duplicate_rows
            },
            {
                "Metric": "Dataset SHA-256",
                "Value": initial_checksum
            }
        ])

        # ------------------------------------------------------------------
        # 11. Preserve original dataset
        # ------------------------------------------------------------------

        verify_file_checksum(
            dataset_path,
            initial_checksum
        )

        checks.append({
            "Validation": "Original dataset preserved",
            "Status": "PASSED",
            "Blocking": True
        })

        warnings_list = list(
            dict.fromkeys(warnings_list)
        )

        validation_checks = pd.DataFrame(checks)

        registration_status = (
            "READY WITH FINDINGS"
            if warnings_list
            else "READY"
        )

        # ------------------------------------------------------------------
        # 12. Generate structured registration summary
        # ------------------------------------------------------------------

        summary = {

            "project_name": PROJECT_NAME,

            "project_version": PROJECT_VERSION,

            "dataset_name": dataset_path.name,

            "dataset_relative_path": (
                dataset_path.relative_to(
                    PROJECT_ROOT
                ).as_posix()
            ),

            "dataset_sha256": initial_checksum,

            "registered_checksum_verified": bool(
                verify_registered_checksum
            ),

            "total_observations": int(original_rows),

            "total_columns": int(original_columns),

            "feature_count": len(FEATURE_COLUMNS),

            "feature_columns": FEATURE_COLUMNS,

            "target_column": TARGET_COLUMN,

            "target_label_mapping": TARGET_LABEL_MAPPING,

            "target_semantics_independently_verified": False,

            "class_counts": class_counts,

            "class_percentages": {
                key: value / original_rows * 100
                for key, value in class_counts.items()
            },

            "class_imbalance_ratio": float(
                class_imbalance_ratio
            ),

            "total_sensor_values": int(
                total_sensor_values
            ),

            "finite_sensor_values": finite_sensor_values,

            "missing_sensor_values": missing_sensor_values,

            "unusable_sensor_values": unusable_sensor_values,

            "complete_finite_rows": complete_finite_rows,

            "usable_sensor_percentage": (
                finite_sensor_values
                / total_sensor_values * 100
            ),

            "redundant_duplicate_rows":
                redundant_duplicate_rows,

            "exact_duplicate_members":
                exact_duplicate_members,

            "unique_feature_groups": int(
                feature_group_ids.nunique()
            ),

            "repeated_feature_groups": int(
                len(repeated_feature_groups)
            ),

            "repeated_feature_rows":
                repeated_feature_rows,

            "conflicting_label_groups": int(
                len(conflicting_label_groups)
            ),

            "conflicting_label_rows":
                conflicting_label_rows,

            "constant_features": constant_features,

            "group_aware_split_review_required": bool(
                not repeated_feature_groups.empty
            ),

            "validation_checks": len(checks),

            "passed_checks": int(
                validation_checks[
                    "Status"
                ].eq("PASSED").sum()
            ),

            "not_evaluated_checks": int(
                validation_checks[
                    "Status"
                ].eq("NOT EVALUATED").sum()
            ),

            "blocking_failures": 0,

            "warnings": warnings_list,

            "errors": [],

            "original_dataset_preserved": True,

            "observations_removed": 0,

            "target_labels_modified": 0,

            "data_cleaning_performed": False,

            "model_training_performed": False,

            "registration_status": registration_status,

            "registration_successful": True,

            "registered_at_utc": utc_timestamp(),

            "execution_time_seconds": round(
                time.perf_counter() - started,
                2
            )
        }

        # ------------------------------------------------------------------
        # 13. Persist validation evidence
        # ------------------------------------------------------------------

        report_registry = {

            "dataset_overview":
                dataset_overview,

            "schema_validation":
                schema_report,

            "column_mapping":
                column_mapping,

            "data_quality_summary":
                quality_summary,

            "class_distribution":
                class_distribution,

            "descriptive_statistics":
                descriptive_statistics,

            "duplicate_summary":
                duplicate_summary,

            "repeated_feature_groups":
                repeated_feature_groups,

            "conflicting_label_groups":
                conflicting_label_groups,

            "validation_checks":
                validation_checks
        }

        artifact_records = []

        for artifact_key, report in (
            report_registry.items()
        ):

            destination = output_paths[
                artifact_key
            ]

            metadata = save_csv_artifact(
                report,
                destination,
                allowed_root=output_dir,
                overwrite=True
            )

            verify_file_checksum(
                destination,
                metadata["sha256"]
            )

            artifact_records.append({
                "artifact": artifact_key,
                "filename": destination.name,
                "sha256": metadata["sha256"],
                "size_bytes": metadata["size_bytes"]
            })

        summary_metadata = save_json_artifact(
            summary,
            output_paths["registration_summary"],
            allowed_root=output_dir,
            overwrite=True
        )

        verify_file_checksum(
            output_paths["registration_summary"],
            summary_metadata["sha256"]
        )

        artifact_records.append({
            "artifact": "registration_summary",
            "filename": REPORT_FILENAMES[
                "registration_summary"
            ],
            "sha256": summary_metadata["sha256"],
            "size_bytes": summary_metadata["size_bytes"]
        })

        # Final integrity check before publishing
        # the successful completion manifest.

        verify_file_checksum(
            dataset_path,
            initial_checksum
        )

        manifest = {

            "dataset_sha256": initial_checksum,

            "registration_successful": True,

            "artifact_count": len(artifact_records),

            "artifacts": artifact_records,

            "generated_at_utc": utc_timestamp()
        }

        save_json_artifact(
            manifest,
            output_paths["artifact_manifest"],
            allowed_root=output_dir,
            overwrite=True
        )

        for warning_message in warnings_list:

            logger.warning(warning_message)

        logger.info(
            "Dataset registration completed: %s",
            registration_status
        )

        return summary

    except Exception as error:

        # Never leave a success manifest after a failure.

        output_paths["artifact_manifest"].unlink(
            missing_ok=True
        )

        failed_summary = {

            "project_name": PROJECT_NAME,

            "dataset_name": dataset_path.name,

            "dataset_sha256": initial_checksum,

            "registration_successful": False,

            "registration_status": "FAILED",

            "error_type": type(error).__name__,

            "errors": [str(error)],

            "warnings": warnings_list,

            "registered_at_utc": utc_timestamp(),

            "execution_time_seconds": round(
                time.perf_counter() - started,
                2
            )
        }

        try:

            save_json_artifact(
                failed_summary,
                output_paths["registration_summary"],
                allowed_root=output_dir,
                overwrite=True
            )

            if checks:

                save_csv_artifact(
                    pd.DataFrame(checks),
                    output_paths["validation_checks"],
                    allowed_root=output_dir,
                    overwrite=True
                )

        except Exception as report_error:

            logger.error(
                "Unable to persist failure evidence: %s",
                report_error
            )

        logger.error(
            "Dataset registration failed: %s",
            error
        )

        raise


# ==========================================================================
# COMMAND-LINE INTERFACE
# ==========================================================================

def build_argument_parser() -> argparse.ArgumentParser:
    """Build the standalone registration CLI."""

    parser = argparse.ArgumentParser(
        description=(
            "Register and validate the Predictive "
            "Maintenance dataset."
        )
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=RAW_DATA_PATH,
        help=(
            "Dataset path inside the project root. "
            "Defaults to the registered repository CSV."
        )
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Output directory inside the project's "
            "validation artifact directory."
        )
    )

    parser.add_argument(
        "--skip-checksum",
        action="store_true",
        help=(
            "Skip comparison against the registered "
            "dataset checksum. Intended for controlled "
            "testing or explicitly approved new datasets."
        )
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "Print the complete registration summary "
            "as JSON."
        )
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {PROJECT_VERSION}"
    )

    return parser


def main(
    argv: list[str] | None = None
) -> int:
    """Execute dataset registration from the command line."""

    parser = build_argument_parser()

    args = parser.parse_args(argv)

    logger = configure_logging()

    try:

        summary = register_dataset(
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            verify_registered_checksum=(
                not args.skip_checksum
            )
        )

        if args.json:

            print(
                json.dumps(
                    summary,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False
                )
            )

        else:

            print("\n" + "=" * 70)

            print("PREDICTIVE MAINTENANCE DATA REGISTRATION")

            print("=" * 70)

            print(
                f"Dataset: "
                f"{summary['dataset_name']}"
            )

            print(
                f"Observations: "
                f"{summary['total_observations']:,}"
            )

            print(
                f"Columns: "
                f"{summary['total_columns']}"
            )

            print(
                f"Numerical Features: "
                f"{summary['feature_count']}"
            )

            print(
                f"Usable Sensor Values: "
                f"{summary['usable_sensor_percentage']:.2f}%"
            )

            print(
                f"Redundant Duplicates: "
                f"{summary['redundant_duplicate_rows']:,}"
            )

            print(
                f"Class Imbalance Ratio: "
                f"{summary['class_imbalance_ratio']:.2f}:1"
            )

            for class_value, count in (
                summary["class_counts"].items()
            ):

                class_name = TARGET_LABEL_MAPPING[
                    int(class_value)
                ]

                print(
                    f"Class {class_value} "
                    f"({class_name}): {count:,}"
                )

            print(
                f"Warnings: "
                f"{len(summary['warnings'])}"
            )

            print(
                f"Status: "
                f"{summary['registration_status']}"
            )

            print("=" * 70)

        return EXIT_SUCCESS

    except (
        DatasetValidationError,
        ArtifactIntegrityError
    ) as error:

        logger.error(
            "Blocking dataset validation failure: %s",
            error
        )

        return EXIT_VALIDATION_FAILURE

    except (
        ProjectError,
        ProjectConfigurationError,
        OSError,
        ValueError
    ) as error:

        logger.error(
            "Dataset registration execution failure: %s",
            error
        )

        return EXIT_EXECUTION_FAILURE

    except Exception:

        logger.exception(
            "Unexpected dataset registration failure."
        )

        return EXIT_EXECUTION_FAILURE


if __name__ == "__main__":

    sys.exit(main())
