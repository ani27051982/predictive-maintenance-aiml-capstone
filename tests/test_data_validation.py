"""Unit, boundary, security and integration tests."""

import json

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import (
    PROJECT_ROOT,
    RAW_DATA_PATH,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    VALID_TARGET_VALUES,
    TARGET_LABEL_MAPPING,
    REGISTERED_DATASET_CHECKSUM,
    CONFIGURATION_READY,
    ProjectConfigurationError,
    resolve_project_path
)

from src.utils import (
    ProjectFileError,
    DatasetValidationError,
    ArtifactIntegrityError,
    normalize_column_name,
    standardize_dataset_columns,
    validate_expected_columns,
    validate_target_column,
    validate_dataset,
    analyze_numeric_column,
    generate_data_quality_summary,
    calculate_class_distribution,
    load_csv_dataset,
    calculate_file_checksum,
    verify_file_checksum,
    validate_safe_path,
    validate_file_exists,
    safe_write_text,
    save_json_artifact,
    load_json_artifact,
    save_csv_artifact
)

from src.data_registration import (
    register_dataset,
    REPORT_FILENAMES
)


# ==========================================================================
# CATEGORY 1: CONFIGURATION TESTS
# ==========================================================================

class TestConfiguration:

    def test_configuration_ready(self):

        assert CONFIGURATION_READY is True


    def test_expected_feature_count(self):

        assert len(FEATURE_COLUMNS) == 6


    def test_expected_column_count(self):

        assert len(EXPECTED_COLUMNS) == 7


    def test_target_excluded_from_features(self):

        assert TARGET_COLUMN not in FEATURE_COLUMNS


    def test_binary_target_configuration(self):

        assert set(VALID_TARGET_VALUES) == {0, 1}


    def test_target_mapping(self):

        assert TARGET_LABEL_MAPPING == {
            0: "Normal",
            1: "Faulty"
        }


    def test_portable_dataset_path(self):

        assert RAW_DATA_PATH.is_relative_to(
            PROJECT_ROOT
        )


    def test_absolute_config_path_rejected(self):

        with pytest.raises(ProjectConfigurationError):

            resolve_project_path(
                PROJECT_ROOT / "outside.csv"
            )


    def test_parent_traversal_rejected(self):

        with pytest.raises(ProjectConfigurationError):

            resolve_project_path(
                "../outside.csv"
            )


# ==========================================================================
# CATEGORY 2: SCHEMA AND COLUMN ALIAS TESTS
# ==========================================================================

class TestSchema:

    def test_valid_canonical_schema(
        self, valid_dataset
    ):

        result = validate_expected_columns(
            valid_dataset
        )

        assert result["valid"] is True


    def test_original_header_aliases(
        self, original_header_dataset
    ):

        canonical, mapping = (
            standardize_dataset_columns(
                original_header_dataset
            )
        )

        assert list(canonical.columns) == EXPECTED_COLUMNS

        assert mapping["lub oil temp"] == (
            "Lub_Oil_Temperature"
        )

        assert mapping["Coolant temp"] == (
            "Coolant_Temperature"
        )


    @pytest.mark.parametrize(
        "column",
        EXPECTED_COLUMNS
    )
    def test_missing_required_column(
        self, valid_dataset, column
    ):

        invalid = valid_dataset.drop(
            columns=column
        )

        result = validate_expected_columns(
            invalid
        )

        assert result["valid"] is False

        assert column in result["missing_columns"]


    def test_unexpected_column(
        self, valid_dataset
    ):

        invalid = valid_dataset.assign(
            Unexpected_Column=1
        )

        result = validate_expected_columns(
            invalid
        )

        assert result["valid"] is False

        assert "Unexpected_Column" in (
            result["unexpected_columns"]
        )


    def test_duplicate_original_columns(
        self, valid_dataset
    ):

        invalid = pd.concat(
            [
                valid_dataset,
                valid_dataset[[FEATURE_COLUMNS[0]]]
            ],
            axis=1
        )

        with pytest.raises(DatasetValidationError):

            standardize_dataset_columns(invalid)


    def test_duplicate_canonical_alias(
        self, original_header_dataset
    ):

        invalid = original_header_dataset.assign(
            Engine_RPM=1500
        )

        with pytest.raises(DatasetValidationError):

            standardize_dataset_columns(invalid)


    @pytest.mark.parametrize(
        "header",
        [
            "Engine RPM",
            "Engine_RPM",
            "engine rpm",
            "  ENGINE RPM  "
        ]
    )
    def test_column_name_normalization(
        self, header
    ):

        assert normalize_column_name(
            header
        ) == "enginerpm"


    def test_reordered_columns(
        self, valid_dataset
    ):

        reordered = valid_dataset[
            list(reversed(EXPECTED_COLUMNS))
        ]

        result = validate_dataset(reordered)

        assert result["valid"] is True

        assert list(
            result["canonical_dataframe"].columns
        ) == EXPECTED_COLUMNS


    def test_original_dataframe_preserved(
        self, original_header_dataset
    ):

        original = original_header_dataset.copy(
            deep=True
        )

        standardize_dataset_columns(
            original_header_dataset
        )

        pd.testing.assert_frame_equal(
            original,
            original_header_dataset,
            check_exact=True
        )


# ==========================================================================
# CATEGORY 3: TARGET VALIDATION TESTS
# ==========================================================================

class TestTarget:

    def test_valid_binary_target(
        self, valid_dataset
    ):

        result = validate_target_column(
            valid_dataset
        )

        assert result["valid"] is True

        assert result["class_counts"] == {
            0: 4,
            1: 4
        }


    @pytest.mark.parametrize(
        "invalid_value",
        [
            -1,
            2,
            99,
            0.5,
            "invalid",
            True,
            False,
            np.inf,
            -np.inf
        ]
    )
    def test_invalid_target_values(
        self, valid_dataset, invalid_value
    ):

        valid_dataset[TARGET_COLUMN] = (
            valid_dataset[TARGET_COLUMN]
            .astype(object)
        )

        valid_dataset.loc[
            0, TARGET_COLUMN
        ] = invalid_value

        result = validate_target_column(
            valid_dataset
        )

        assert result["valid"] is False

        assert result["invalid_values"] >= 1


    @pytest.mark.parametrize(
        "missing_value",
        [None, np.nan, pd.NA]
    )
    def test_missing_target_values(
        self, valid_dataset, missing_value
    ):

        valid_dataset[TARGET_COLUMN] = (
            valid_dataset[TARGET_COLUMN]
            .astype(object)
        )

        valid_dataset.loc[
            0, TARGET_COLUMN
        ] = missing_value

        result = validate_target_column(
            valid_dataset
        )

        assert result["valid"] is False

        assert result["missing_values"] == 1


    @pytest.mark.parametrize(
        "class_value",
        [0, 1]
    )
    def test_single_class_rejected(
        self, valid_dataset, class_value
    ):

        valid_dataset[TARGET_COLUMN] = class_value

        result = validate_target_column(
            valid_dataset
        )

        assert result["valid"] is False


    def test_missing_target_column(
        self, valid_dataset
    ):

        result = validate_target_column(
            valid_dataset.drop(
                columns=TARGET_COLUMN
            )
        )

        assert result["valid"] is False


    def test_numeric_string_targets(
        self, valid_dataset
    ):

        valid_dataset[TARGET_COLUMN] = (
            valid_dataset[TARGET_COLUMN].astype(str)
        )

        result = validate_target_column(
            valid_dataset
        )

        assert result["valid"] is True


    def test_empty_target(
        self, valid_dataset
    ):

        result = validate_target_column(
            valid_dataset.iloc[0:0]
        )

        assert result["valid"] is False


    def test_class_distribution_reconciles(
        self, valid_dataset
    ):

        distribution = calculate_class_distribution(
            valid_dataset
        )

        assert distribution[
            "Observation Count"
        ].sum() == len(valid_dataset)

        assert np.isclose(
            distribution["Percentage"].sum(),
            100.0
        )


# ==========================================================================
# CATEGORY 4: NUMERICAL DIAGNOSTIC TESTS
# ==========================================================================

class TestNumericalDiagnostics:

    def test_finite_measurements(self):

        series = pd.Series(
            [1.0, 2.0, 3.0]
        )

        result = analyze_numeric_column(series)

        assert result["finite_mask"].sum() == 3

        assert result["unusable_mask"].sum() == 0


    def test_missing_measurements(self):

        series = pd.Series(
            [1.0, None, np.nan]
        )

        result = analyze_numeric_column(series)

        assert result[
            "original_missing_mask"
        ].sum() == 2


    def test_invalid_numeric_strings(self):

        series = pd.Series(
            [1.0, "invalid", "unknown"]
        )

        result = analyze_numeric_column(series)

        assert result[
            "conversion_failure_mask"
        ].sum() == 2


    def test_boolean_measurements(self):

        series = pd.Series(
            [1.0, True, False],
            dtype=object
        )

        result = analyze_numeric_column(series)

        assert result["boolean_mask"].sum() == 2

        assert result["finite_mask"].sum() == 1


    def test_positive_infinity(self):

        result = analyze_numeric_column(
            pd.Series([1.0, np.inf])
        )

        assert result[
            "positive_infinity_mask"
        ].sum() == 1


    def test_negative_infinity(self):

        result = analyze_numeric_column(
            pd.Series([1.0, -np.inf])
        )

        assert result[
            "negative_infinity_mask"
        ].sum() == 1


    def test_numeric_strings_accepted(self):

        result = analyze_numeric_column(
            pd.Series(["1.5", "2.7", "3"])
        )

        assert result["finite_mask"].sum() == 3


    def test_zero_and_negative_values_preserved(self):

        result = analyze_numeric_column(
            pd.Series([-1.0, 0.0, 1.0])
        )

        assert result["finite_mask"].sum() == 3


    def test_mixed_diagnostic_counts_reconcile(self):

        series = pd.Series(
            [
                1.0,
                None,
                "invalid",
                True,
                np.inf,
                -np.inf
            ],
            dtype=object
        )

        result = analyze_numeric_column(series)

        assert (
            result["finite_mask"].sum()
            + result["unusable_mask"].sum()
        ) == len(series)


    def test_feature_quality_summary(
        self, valid_dataset
    ):

        report = generate_data_quality_summary(
            valid_dataset
        )

        assert len(report) == len(FEATURE_COLUMNS)

        assert report["Finite Values"].sum() == (
            len(valid_dataset) * len(FEATURE_COLUMNS)
        )


# ==========================================================================
# CATEGORY 5: DATASET VALIDATION TESTS
# ==========================================================================

class TestDatasetValidation:

    def test_complete_valid_dataset(
        self, valid_dataset
    ):

        result = validate_dataset(valid_dataset)

        assert result["valid"] is True

        assert result["total_observations"] == 8

        assert result["total_columns"] == 7


    def test_original_header_dataset(
        self, original_header_dataset
    ):

        result = validate_dataset(
            original_header_dataset
        )

        assert result["valid"] is True


    def test_partial_missing_sensor(
        self, valid_dataset
    ):

        feature = FEATURE_COLUMNS[0]

        valid_dataset[feature] = (
            valid_dataset[feature].astype(float)
        )

        valid_dataset.loc[
            0, feature
        ] = np.nan

        result = validate_dataset(valid_dataset)

        assert result["valid"] is True

        assert result["unusable_sensor_values"] == 1

        assert result["warnings"]


    def test_entire_feature_missing(
        self, valid_dataset
    ):

        valid_dataset[
            FEATURE_COLUMNS[0]
        ] = np.nan

        result = validate_dataset(valid_dataset)

        assert result["valid"] is False


    def test_entire_feature_infinite(
        self, valid_dataset
    ):

        valid_dataset[
            FEATURE_COLUMNS[0]
        ] = np.inf

        result = validate_dataset(valid_dataset)

        assert result["valid"] is False


    def test_exact_duplicate_detection(
        self, valid_dataset
    ):

        duplicated = pd.concat(
            [
                valid_dataset,
                valid_dataset.iloc[[0]]
            ],
            ignore_index=True
        )

        result = validate_dataset(duplicated)

        assert result["valid"] is True

        assert result[
            "redundant_duplicate_rows"
        ] == 1


    def test_empty_dataset(
        self, valid_dataset
    ):

        result = validate_dataset(
            valid_dataset.iloc[0:0]
        )

        assert result["valid"] is False


    def test_input_dataset_not_modified(
        self, valid_dataset
    ):

        original = valid_dataset.copy(
            deep=True
        )

        validate_dataset(valid_dataset)

        pd.testing.assert_frame_equal(
            original,
            valid_dataset,
            check_exact=True
        )


# ==========================================================================
# CATEGORY 6: CSV AND ARTIFACT TESTS
# ==========================================================================

class TestFileOperations:

    def test_csv_round_trip(
        self, synthetic_csv
    ):

        loaded = load_csv_dataset(
            synthetic_csv
        )

        assert loaded.shape == (8, 7)


    def test_missing_csv_file(
        self, tmp_path
    ):

        with pytest.raises(ProjectFileError):

            load_csv_dataset(
                tmp_path / "missing.csv"
            )


    def test_empty_csv_file(
        self, tmp_path
    ):

        path = tmp_path / "empty.csv"

        path.write_text(
            "",
            encoding="utf-8"
        )

        with pytest.raises(ProjectFileError):

            load_csv_dataset(path)


    def test_header_only_csv(
        self, tmp_path
    ):

        path = tmp_path / "header_only.csv"

        path.write_text(
            "a,b,c\n",
            encoding="utf-8"
        )

        with pytest.raises(DatasetValidationError):

            load_csv_dataset(path)


    def test_duplicate_csv_header(
        self, tmp_path
    ):

        path = tmp_path / "duplicate.csv"

        path.write_text(
            "a,a\n1,2\n",
            encoding="utf-8"
        )

        with pytest.raises(DatasetValidationError):

            load_csv_dataset(path)


    def test_empty_csv_column_name(
        self, tmp_path
    ):

        path = tmp_path / "empty_header.csv"

        path.write_text(
            "a,,b\n1,2,3\n",
            encoding="utf-8"
        )

        with pytest.raises(DatasetValidationError):

            load_csv_dataset(path)


    @pytest.mark.parametrize(
        "contents",
        [
            "a,b\n1,2,3\n",
            "a,b,c\n1,2\n"
        ]
    )
    def test_malformed_csv_records(
        self, tmp_path, contents
    ):

        path = tmp_path / "malformed.csv"

        path.write_text(
            contents,
            encoding="utf-8"
        )

        with pytest.raises(DatasetValidationError):

            load_csv_dataset(path)


    def test_json_artifact_round_trip(
        self, tmp_path
    ):

        path = tmp_path / "sample.json"

        expected = {
            "status": "READY",
            "count": 8
        }

        save_json_artifact(
            expected,
            path,
            allowed_root=tmp_path
        )

        assert load_json_artifact(path) == expected


    def test_csv_artifact_round_trip(
        self, tmp_path, valid_dataset
    ):

        path = tmp_path / "sample.csv"

        save_csv_artifact(
            valid_dataset,
            path,
            allowed_root=tmp_path
        )

        loaded = load_csv_dataset(path)

        pd.testing.assert_frame_equal(
            valid_dataset,
            loaded
        )


    def test_nonfinite_json_rejected(
        self, tmp_path
    ):

        with pytest.raises(ValueError):

            save_json_artifact(
                {"invalid": float("nan")},
                tmp_path / "invalid.json",
                allowed_root=tmp_path
            )


    def test_overwrite_protection(
        self, tmp_path
    ):

        path = tmp_path / "protected.txt"

        safe_write_text(
            "original",
            path,
            allowed_root=tmp_path
        )

        with pytest.raises(ProjectFileError):

            safe_write_text(
                "modified",
                path,
                allowed_root=tmp_path,
                overwrite=False
            )

        assert path.read_text(
            encoding="utf-8"
        ) == "original"


    def test_explicit_overwrite(
        self, tmp_path
    ):

        path = tmp_path / "replaceable.txt"

        safe_write_text(
            "original",
            path,
            allowed_root=tmp_path
        )

        safe_write_text(
            "updated",
            path,
            allowed_root=tmp_path,
            overwrite=True
        )

        assert path.read_text(
            encoding="utf-8"
        ) == "updated"


# ==========================================================================
# CATEGORY 7: SECURITY AND INTEGRITY TESTS
# ==========================================================================

class TestSecurityAndIntegrity:

    def test_correct_checksum(
        self, synthetic_csv
    ):

        checksum = calculate_file_checksum(
            synthetic_csv
        )

        assert verify_file_checksum(
            synthetic_csv,
            checksum
        ) is True


    def test_incorrect_checksum(
        self, synthetic_csv
    ):

        with pytest.raises(ArtifactIntegrityError):

            verify_file_checksum(
                synthetic_csv,
                "0" * 64
            )


    def test_modified_file_detected(
        self, tmp_path
    ):

        path = tmp_path / "sample.txt"

        path.write_text(
            "original",
            encoding="utf-8"
        )

        checksum = calculate_file_checksum(path)

        path.write_text(
            "modified",
            encoding="utf-8"
        )

        with pytest.raises(ArtifactIntegrityError):

            verify_file_checksum(
                path,
                checksum
            )


    def test_safe_path_inside_root(
        self, tmp_path
    ):

        result = validate_safe_path(
            tmp_path / "sample.csv",
            tmp_path
        )

        assert result.is_relative_to(
            tmp_path.resolve()
        )


    def test_path_traversal_rejected(
        self, tmp_path
    ):

        with pytest.raises(ProjectFileError):

            validate_safe_path(
                tmp_path / ".." / "outside.csv",
                tmp_path
            )


    def test_external_artifact_write_rejected(
        self, tmp_path
    ):

        with pytest.raises(ProjectFileError):

            safe_write_text(
                "invalid",
                tmp_path / ".." / "outside.txt",
                allowed_root=tmp_path
            )


    def test_registered_dataset_checksum(self):

        assert verify_file_checksum(
            RAW_DATA_PATH,
            REGISTERED_DATASET_CHECKSUM
        ) is True


# ==========================================================================
# CATEGORY 8: REGISTRATION INTEGRATION TESTS
# ==========================================================================

class TestRegistrationIntegration:

    def test_successful_registration(
        self, synthetic_csv, isolated_workspace
    ):

        result = register_dataset(
            dataset_path=synthetic_csv,
            output_dir=isolated_workspace["output"],
            verify_registered_checksum=False
        )

        assert result[
            "registration_successful"
        ] is True

        assert result["total_observations"] == 8

        assert result["total_columns"] == 7

        assert result["feature_count"] == 6

        assert result["blocking_failures"] == 0


    def test_all_registration_artifacts_created(
        self, synthetic_csv, isolated_workspace
    ):

        output = isolated_workspace["output"]

        register_dataset(
            synthetic_csv,
            output,
            verify_registered_checksum=False
        )

        for filename in REPORT_FILENAMES.values():

            assert (output / filename).is_file()


    def test_registration_manifest_integrity(
        self, synthetic_csv, isolated_workspace
    ):

        output = isolated_workspace["output"]

        register_dataset(
            synthetic_csv,
            output,
            verify_registered_checksum=False
        )

        manifest = load_json_artifact(
            output / "artifact_manifest.json"
        )

        assert manifest[
            "registration_successful"
        ] is True

        assert manifest["artifact_count"] == (
            len(REPORT_FILENAMES) - 1
        )

        assert len(manifest["artifacts"]) == (
            manifest["artifact_count"]
        )

        for artifact in manifest["artifacts"]:

            path = output / artifact["filename"]

            assert verify_file_checksum(
                path,
                artifact["sha256"]
            )

            assert path.stat().st_size == (
                artifact["size_bytes"]
            )


    def test_registration_preserves_input(
        self, synthetic_csv, isolated_workspace
    ):

        before = calculate_file_checksum(
            synthetic_csv
        )

        register_dataset(
            synthetic_csv,
            isolated_workspace["output"],
            verify_registered_checksum=False
        )

        after = calculate_file_checksum(
            synthetic_csv
        )

        assert before == after


    def test_registered_checksum_enforced(
        self, synthetic_csv, isolated_workspace
    ):

        with pytest.raises(ArtifactIntegrityError):

            register_dataset(
                synthetic_csv,
                isolated_workspace["output"],
                verify_registered_checksum=True
            )


    def test_invalid_target_blocks_registration(
        self, valid_dataset, isolated_workspace
    ):

        valid_dataset.loc[
            0, TARGET_COLUMN
        ] = 99

        valid_dataset.to_csv(
            isolated_workspace["dataset"],
            index=False
        )

        with pytest.raises(DatasetValidationError):

            register_dataset(
                isolated_workspace["dataset"],
                isolated_workspace["output"],
                verify_registered_checksum=False
            )


    def test_conflicting_labels_detected(
        self, valid_dataset, isolated_workspace
    ):

        conflicting = valid_dataset.iloc[[0]].copy()

        conflicting[TARGET_COLUMN] = 1

        combined = pd.concat(
            [valid_dataset, conflicting],
            ignore_index=True
        )

        combined.to_csv(
            isolated_workspace["dataset"],
            index=False
        )

        result = register_dataset(
            isolated_workspace["dataset"],
            isolated_workspace["output"],
            verify_registered_checksum=False
        )

        assert result[
            "conflicting_label_groups"
        ] == 1

        assert result[
            "conflicting_label_rows"
        ] == 2

        assert result[
            "group_aware_split_review_required"
        ] is True


    def test_repeated_feature_group_detected(
        self, valid_dataset, isolated_workspace
    ):

        combined = pd.concat(
            [
                valid_dataset,
                valid_dataset.iloc[[0]]
            ],
            ignore_index=True
        )

        combined.to_csv(
            isolated_workspace["dataset"],
            index=False
        )

        result = register_dataset(
            isolated_workspace["dataset"],
            isolated_workspace["output"],
            verify_registered_checksum=False
        )

        assert result[
            "repeated_feature_groups"
        ] == 1

        assert result[
            "redundant_duplicate_rows"
        ] == 1


    def test_constant_feature_detected(
        self, valid_dataset, isolated_workspace
    ):

        feature = FEATURE_COLUMNS[0]

        valid_dataset[feature] = 1500

        valid_dataset.to_csv(
            isolated_workspace["dataset"],
            index=False
        )

        result = register_dataset(
            isolated_workspace["dataset"],
            isolated_workspace["output"],
            verify_registered_checksum=False
        )

        assert feature in result[
            "constant_features"
        ]


    def test_partial_missing_values_reported(
        self, valid_dataset, isolated_workspace
    ):

        feature = FEATURE_COLUMNS[0]

        valid_dataset[feature] = (
            valid_dataset[feature].astype(float)
        )

        valid_dataset.loc[
            0, feature
        ] = np.nan

        valid_dataset.to_csv(
            isolated_workspace["dataset"],
            index=False
        )

        result = register_dataset(
            isolated_workspace["dataset"],
            isolated_workspace["output"],
            verify_registered_checksum=False
        )

        assert result[
            "missing_sensor_values"
        ] == 1

        assert result[
            "unusable_sensor_values"
        ] == 1

        assert result[
            "complete_finite_rows"
        ] == 7


    def test_failure_invalidates_success_manifest(
        self, synthetic_csv, isolated_workspace
    ):

        output = isolated_workspace["output"]

        register_dataset(
            synthetic_csv,
            output,
            verify_registered_checksum=False
        )

        manifest_path = (
            output / "artifact_manifest.json"
        )

        assert manifest_path.exists()

        invalid = load_csv_dataset(
            synthetic_csv
        )

        invalid[TARGET_COLUMN] = 99

        invalid.to_csv(
            synthetic_csv,
            index=False
        )

        with pytest.raises(DatasetValidationError):

            register_dataset(
                synthetic_csv,
                output,
                verify_registered_checksum=False
            )

        assert not manifest_path.exists()

        failed_summary = load_json_artifact(
            output / "registration_summary.json"
        )

        assert failed_summary[
            "registration_successful"
        ] is False


    def test_registration_output_outside_root_rejected(
        self, synthetic_csv, tmp_path
    ):

        with pytest.raises(ProjectFileError):

            register_dataset(
                synthetic_csv,
                tmp_path / "external_output",
                verify_registered_checksum=False
            )


# ==========================================================================
# CATEGORY 9: COMMAND-LINE INTERFACE TESTS
# ==========================================================================

class TestCommandLineInterface:

    def test_cli_help(
        self, cli_runner
    ):

        result = cli_runner("--help")

        assert result.returncode == 0

        assert "--dataset" in result.stdout

        assert "--output-dir" in result.stdout


    def test_cli_version(
        self, cli_runner
    ):

        result = cli_runner("--version")

        assert result.returncode == 0

        assert result.stdout.strip()


    def test_cli_invalid_argument(
        self, cli_runner
    ):

        result = cli_runner(
            "--invalid-test-argument"
        )

        assert result.returncode == 2


    def test_cli_success_exit_code(
        self,
        cli_runner,
        synthetic_csv,
        isolated_workspace
    ):

        result = cli_runner(
            "--dataset",
            synthetic_csv,
            "--output-dir",
            isolated_workspace["output"],
            "--skip-checksum",
            "--json"
        )

        assert result.returncode == 0, result.stderr

        summary = json.loads(result.stdout)

        assert summary[
            "registration_successful"
        ] is True


    def test_cli_checksum_failure_exit_code(
        self,
        cli_runner,
        synthetic_csv,
        isolated_workspace
    ):

        result = cli_runner(
            "--dataset",
            synthetic_csv,
            "--output-dir",
            isolated_workspace["output"]
        )

        assert result.returncode == 1


    def test_cli_invalid_schema_exit_code(
        self,
        cli_runner,
        valid_dataset,
        isolated_workspace
    ):

        invalid = valid_dataset.drop(
            columns=FEATURE_COLUMNS[0]
        )

        invalid.to_csv(
            isolated_workspace["dataset"],
            index=False
        )

        result = cli_runner(
            "--dataset",
            isolated_workspace["dataset"],
            "--output-dir",
            isolated_workspace["output"],
            "--skip-checksum"
        )

        assert result.returncode == 1


    def test_cli_missing_file_exit_code(
        self,
        cli_runner,
        isolated_workspace
    ):

        result = cli_runner(
            "--dataset",
            isolated_workspace["root"] / "missing.csv",
            "--output-dir",
            isolated_workspace["output"],
            "--skip-checksum"
        )

        assert result.returncode == 2
