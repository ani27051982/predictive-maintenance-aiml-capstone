# Solution Architecture

## 1. Overview

This project implements an end-to-end machine learning
solution for classifying recorded engine conditions using
six numerical sensor measurements.

## 2. Machine Learning Architecture


```mermaid
flowchart TD
    A[Registered Engine Dataset] --> B[Schema and Integrity Validation]
    B --> C[Data Preparation]
    C --> D[Stratified Training Partition]
    C --> E[Reserved Holdout Partition]
    D --> F[Leakage-Safe Cross-Validation]
    F --> G[Baseline and Candidate Experiments]
    G --> H[Hyperparameter Optimization]
    H --> I[MLflow Experiment Tracking]
    I --> J[Best Eligible Configuration]
    J --> K[Final Training]
    K --> L[Frozen Model]
    L --> M[Holdout Evaluation]
    E --> M
    M --> N[SHAP and Feature Importance]
    M --> O[Model Persistence]
    N --> P[Maintenance Decision Support]
    O --> P
```


## 3. GitHub Actions Architecture


```mermaid
flowchart TD
    A[GitHub Push or Manual Dispatch] --> B[Data Registration Job]
    B --> C[Data Preparation Job]
    C --> D[Upload Prepared Datasets]
    D --> E[Download Prepared Datasets]
    E --> F[Verify Artifact Manifest]
    F --> G[Model Building Job]
    G --> H[Cross-Validation and Tuning]
    H --> I[MLflow Experiment Tracking]
    I --> J[Best Model Selection]
    J --> K[Final Training and Evaluation]
    K --> L[Upload Trained Model]
    K --> M[Upload Experiment Evidence]
    L --> N[Workflow Verification]
    M --> N
```


## 4. Architectural Decisions

| Decision | Rationale |
|---|---|
| Stratified train-test split | Preserve class representation |
| Training-only cross-validation | Avoid holdout-based selection |
| Scikit-learn pipelines | Fit preprocessing within training folds |
| Macro F1 selection | Balance performance across both classes |
| MLflow tracking | Preserve experiment lineage |
| Frozen classification threshold | Prevent holdout threshold optimization |
| SHA-256 manifests | Detect artifact integrity failures |
| Joblib persistence | Preserve the complete fitted pipeline |
| Pytest regression tests | Validate reusable implementation |
| Explicit artifact transfer | Verify cross-job data consumption |

## 5. Security and Governance

- GitHub credentials are excluded from repository files.
- Repository publication uses an explicit file inventory.
- Serialized models must be loaded only from trusted sources.
- Artifact checksums are verified before model deserialization.
- The original notebook model is preserved.
- Synthetic smoke-test results are not project performance results.

## 6. Workflow Status

The architecture describes the approved workflow design.

Remote GitHub Actions execution evidence is maintained
separately from notebook evaluation evidence.

See the [GitHub Actions page](https://github.com/ani27051982/predictive-maintenance-aiml-capstone/actions)
for actual workflow execution status.
