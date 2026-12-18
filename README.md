# Predictive Maintenance — AI/ML Capstone Project

[![GitHub Actions](https://github.com/ani27051982/predictive-maintenance-aiml-capstone/actions/workflows/pipeline.yml/badge.svg?branch=main)](https://github.com/ani27051982/predictive-maintenance-aiml-capstone/actions/workflows/pipeline.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/ani27051982/predictive-maintenance-aiml-capstone/badges/coverage.json)](https://github.com/ani27051982/predictive-maintenance-aiml-capstone/actions/workflows/pipeline.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?logo=mlflow&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-Automated%20Testing-0A9EDC?logo=pytest&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-8B5CF6)
![Milestone](https://img.shields.io/badge/Milestone-Interim%20Submission-blue)

> An end-to-end machine learning implementation for engine
> condition classification, combining leakage-safe data
> preparation, model experimentation, explainable AI,
> automated testing and reproducible workflow engineering.

**Author:** Animesh Kumar Dubey
**Institution:** Great Learning
**Milestone:** AIML Capstone — Interim Submission

---

## Table of Contents

- [Executive Overview](#executive-overview)
- [Business Problem](#business-problem)
- [Project Highlights](#project-highlights)
- [Solution Architecture](#solution-architecture)
- [Dataset Overview](#dataset-overview)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Data Preparation](#data-preparation)
- [Model Experimentation](#model-experimentation)
- [Model Evaluation](#model-evaluation)
- [Explainable AI](#explainable-ai)
- [Experiment Tracking](#experiment-tracking)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Execution](#execution)
- [Automated Testing](#automated-testing)
- [GitHub Actions](#github-actions)
- [Business Recommendations](#business-recommendations)
- [Limitations](#limitations)
- [Security and Governance](#security-and-governance)
- [Author and Acknowledgements](#author-and-acknowledgements)

---

## Executive Overview

Unexpected engine breakdowns can increase operational
downtime, maintenance costs and safety risks.

This project investigates whether numerical engine sensor
measurements can support the classification of recorded
normal and faulty engine conditions.

The solution integrates exploratory data analysis,
reproducible data preparation, multiple machine learning
algorithms, hyperparameter optimization, experiment
tracking, model evaluation and explainability.

The selected notebook model is a tuned
**Random Forest** classifier.

---

## Business Problem

Reactive maintenance can result in:

- Unexpected equipment downtime.
- Increased repair and replacement costs.
- Reduced operational productivity.
- Potential equipment damage and safety risks.

The objective is to develop a data-driven maintenance
decision-support prototype that identifies recorded
faulty engine conditions from available sensor readings.

The current dataset does not establish a future failure
prediction horizon.

---

## Project Highlights

| Component | Verified Notebook Result |
|---|---:|
| Dataset observations | 19,535 |
| Predictive features | 6 |
| Training observations | 15,628 |
| Holdout observations | 3,907 |
| Reference baselines | 2 |
| Candidate algorithms | 6 |
| Default configurations | 8 |
| Hyperparameter trials | 120 |
| Cross-validation folds | 5 |
| Selected model | Random Forest |
| Holdout accuracy | 65.09% |
| Holdout Macro F1 | 63.31% |
| Faulty condition recall | 69.06% |
| ROC AUC | 0.69 |

---

## Solution Architecture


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


Detailed architectural decisions are available in
[Architecture Documentation](docs/architecture.md).

---

## Dataset Overview

| Feature | Description | Data Type |
|---|---|---|
| `Engine_RPM` | Engine rotational speed | Numerical |
| `Lub_Oil_Pressure` | Lubricating oil pressure | Numerical |
| `Fuel_Pressure` | Fuel system pressure | Numerical |
| `Coolant_Pressure` | Coolant system pressure | Numerical |
| `Lub_Oil_Temperature` | Lubricating oil temperature | Numerical |
| `Coolant_Temperature` | Coolant temperature | Numerical |

### Target Distribution

| Engine Condition | Observations | Percentage |
|---|---:|---:|
| Normal | 7,218 | 36.95% |
| Faulty | 12,317 | 63.05% |

Target encoding adopted by the project:

- `0`: Normal engine condition
- `1`: Faulty engine condition

See [Dataset Documentation](docs/dataset.md) for
data provenance, schema and limitations.

---

## Exploratory Data Analysis

The exploratory analysis includes:

- Dataset structure and quality assessment.
- Univariate feature distributions.
- Bivariate feature-target relationships.
- Multivariate relationships.
- Correlation and multicollinearity analysis.
- Outlier and anomaly exploration.
- Statistical and business interpretation.

Engine rotational speed demonstrated the strongest
individual descriptive relationship with the target
among the six available sensor features.

Individual feature distributions nevertheless overlap
substantially between normal and faulty conditions.

These findings support multivariate modeling rather
than relying exclusively on individual sensor thresholds.

---

## Data Preparation

The preparation pipeline performs:

1. Registered dataset validation.
2. Column-name standardization.
3. Numerical and target validation.
4. Data quality checks.
5. Stratified train-test splitting.
6. Partition isolation verification.
7. Portable artifact generation.
8. SHA-256 manifest verification.

Preprocessing is fitted within the training workflow
to prevent information leakage.

The reserved holdout partition is excluded from model
selection and hyperparameter optimization.

---

## Model Experimentation

### Reference Baselines

- Dummy Classifier
- Logistic Regression

### Candidate Models

- Decision Tree
- Bagging Classifier
- Random Forest
- AdaBoost
- Gradient Boosting
- XGBoost

### Selection Strategy

| Setting | Value |
|---|---|
| Cross-validation | Stratified K-Fold |
| Number of folds | 5 |
| Primary metric | Macro F1 |
| Hyperparameter trials | 120 |
| Random seed | 42 |
| Classification threshold | 0.50 |

The best eligible configuration is selected using
training-only cross-validation.

---

## Model Evaluation

### Selected Model

**Random Forest — Tuned Configuration**

### Verified Notebook Holdout Results

| Metric | Result |
|---|---:|
| Accuracy | 65.09% |
| Balanced Accuracy | 63.69% |
| Macro F1 | 63.31% |
| Weighted F1 | 65.42% |
| Faulty Precision | 73.86% |
| Faulty Recall | 69.06% |
| Normal Recall | 58.31% |
| ROC AUC | 0.69 |
| Average Precision | 0.79 |
| Brier Score | 0.22 |
| Matthews Correlation Coefficient | 0.27 |

### Confusion Matrix

| Actual / Predicted | Normal | Faulty |
|---|---:|---:|
| Normal | 842 | 602 |
| Faulty | 762 | 1,701 |

The model correctly identifies approximately
69.06% of recorded
faulty holdout observations.

The remaining false-negative predictions demonstrate
why additional operational validation and maintenance
expert review are necessary.

These results are from the notebook holdout evaluation,
not an unverified remote workflow run.

---

## Explainable AI

The project incorporates:

- Permutation feature importance.
- SHAP global feature importance.
- SHAP local prediction explanations.
- Classification error analysis.
- Probability calibration assessment.

Explainability helps maintenance stakeholders understand
model behavior and investigate prediction outcomes.

Feature importance does not establish causality.

---

## Experiment Tracking

MLflow is used to preserve experiment lineage, parameters,
cross-validation metrics and evaluation evidence.

The project includes a portable experiment configuration
for reproducible execution.

See [Experimentation Documentation](docs/experimentation.md)
for the detailed methodology.

---

## Repository Structure

```text
predictive-maintenance-aiml-capstone/
├── .github/
│   └── workflows/
├── config/
│   ├── data_preparation_config.json
│   └── modeling_experiment_plan.json
├── data/
│   └── engine_data.csv
├── docs/
│   ├── architecture.md
│   ├── dataset.md
│   └── experimentation.md
├── models/
│   ├── best_model.joblib
│   ├── model_metadata.json
│   ├── model_signature.json
│   └── model_manifest.json
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── utils.py
│   ├── data_registration.py
│   ├── preparation_helpers.py
│   ├── data_preparation.py
│   ├── modeling_helpers.py
│   ├── model_training.py
│   └── model_evaluation.py
├── tests/
│   ├── test_data_validation.py
│   ├── test_data_preparation.py
│   ├── test_modeling.py
│   └── training_probe.csv
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Installation

Python version used by the notebook:

**3.13**

Clone the repository:

```bash
git clone https://github.com/ani27051982/predictive-maintenance-aiml-capstone.git
cd predictive-maintenance-aiml-capstone
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the pinned direct dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The dependency versions reflect the notebook runtime.
Clean-environment compatibility is verified separately
through workflow execution.

---

## Execution

### 1. Inspect Dataset Registration

```bash
python -m src.data_registration --help
```

### 2. Prepare the Dataset

```bash
python -m src.data_preparation \
  --dataset data/engine_data.csv \
  --config config/data_preparation_config.json \
  --output-dir artifacts/prepared-datasets
```

### 3. Create the Local Experiment Directory

```bash
python -c "from pathlib import Path; Path('artifacts/mlflow').mkdir(parents=True, exist_ok=True)"
```

### 4. Execute Model Experimentation

```bash
python -m src.model_training \
  --prepared-artifact artifacts/prepared-datasets \
  --config config/modeling_experiment_plan.json \
  --output-dir artifacts/trained-model \
  --tracking-uri sqlite:///artifacts/mlflow/mlflow.db \
  --experiment-name predictive-maintenance-local
```

### 5. Evaluate the Selected Model

```bash
python -m src.model_evaluation \
  --prepared-artifact artifacts/prepared-datasets \
  --model-dir artifacts/trained-model \
  --config config/modeling_experiment_plan.json \
  --output-dir artifacts/evaluation \
  --tracking-uri sqlite:///artifacts/mlflow/mlflow.db \
  --experiment-name predictive-maintenance-local
```

These commands write generated models and experiment
results to the ignored `artifacts/` directory.

The original verified notebook model in `models/`
is not overwritten.

The full experimentation workflow can require substantial
execution time depending on the available CPU resources.

---

## Automated Testing

Run the repository regression tests:

```bash
python -m pytest tests/ -v
```

Run modeling-specific regression tests:

```bash
python -m pytest tests/test_modeling.py -v
```

Testing covers dataset validation, preparation integrity,
pipeline reconstruction, parameter validation, artifact
security and persisted-model prediction equivalence.

---

## GitHub Actions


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


The workflow is designed around three dependent jobs:

| Job | Responsibility |
|---|---|
| Data Registration | Dataset schema and integrity verification |
| Data Preparation | Reproducible splitting and artifact upload |
| Model Building | Artifact download, experimentation and model persistence |

The prepared dataset is transferred through a GitHub
Actions workflow artifact.

The trained model and experiment evidence are made
available for subsequent verification.

Workflow triggers:

- Push to the approved main branch.
- Manual workflow dispatch.

Actual execution status is available on the
[GitHub Actions page](https://github.com/ani27051982/predictive-maintenance-aiml-capstone/actions).

The dynamic workflow badge reflects GitHub's reported
workflow status when the workflow becomes available.

---

## Business Recommendations

- Use model predictions as maintenance inspection signals.
- Prioritize investigation of potentially faulty observations.
- Monitor false-negative and false-positive outcomes.
- Combine model predictions with engineering expertise.
- Collect equipment identifiers and timestamped observations.
- Validate performance across different equipment populations.
- Establish operational maintenance costs before selecting
  business-specific decision thresholds.

---

## Limitations

- Equipment identifiers are unavailable.
- Observation timestamps are unavailable.
- A future failure prediction horizon is not defined.
- Sensor measurement units are not independently verified.
- Equipment-level generalization has not been established.
- The selected model demonstrates moderate discrimination.
- Autonomous safety-critical usage is not approved.

The implementation classifies recorded engine conditions
and does not establish remaining useful life or a verified
future failure probability.

---

## Security and Governance

- Credentials are excluded from repository files.
- Model artifacts are protected by SHA-256 checksums.
- Preprocessing is fitted without holdout leakage.
- Model selection is based on training-only evidence.
- Synthetic testing results are kept separate.
- Generated experiment databases and temporary artifacts
  are excluded from Git.
- Serialized models must be loaded only from trusted sources.
- Public dataset publication permission has been confirmed
  by the project author.

---

## Author and Acknowledgements

**Animesh Kumar Dubey**

Great Learning — Artificial Intelligence and Machine
Learning Capstone Project.

Acknowledgement to Great Learning for the academic
project framework and supplied dataset.

This repository documents the interim project
implementation and associated engineering evidence.

---
