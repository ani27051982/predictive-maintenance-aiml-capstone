# Model Experimentation and Evaluation

## 1. Experimentation Strategy

| Component | Configuration |
|---|---:|
| Reference baselines | 2 |
| Candidate algorithms | 6 |
| Default configurations | 8 |
| Hyperparameter trials | 120 |
| Cross-validation folds | 5 |
| Planned cross-validation fits | 640 |
| Primary selection metric | Macro F1 |
| Classification threshold | 0.50 |
| Random seed | 42 |

## 2. Reference Baselines

- Dummy Classifier
- Logistic Regression

## 3. Candidate Algorithms

- Decision Tree
- Bagging Classifier
- Random Forest
- AdaBoost
- Gradient Boosting
- XGBoost

## 4. Model Selection

Model selection is performed using training-only
cross-validation.

The approved portable experiment plan preserves the
candidate configurations and deterministic ranking policy.

Selected notebook model: **Random Forest**

Selected configuration:
**TUNED**

## 5. Verified Notebook Holdout Evaluation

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

## 6. Confusion Matrix

| Actual / Predicted | Normal | Faulty |
|---|---:|---:|
| Normal | 842 | 602 |
| Faulty | 762 | 1,701 |

False-negative predictions are particularly important
because they represent recorded faulty observations
classified as normal.

False-positive predictions can result in unnecessary
maintenance inspections.

## 7. MLflow Experiment Tracking

Experiment tracking preserves:

- Candidate model identity.
- Default and tuned parameters.
- Cross-validation metric results.
- Fold-level evaluation evidence.
- Selected model configuration.
- Final training and evaluation metadata.
- Model and artifact integrity information.

## 8. Model Explainability

The notebook includes permutation feature importance and
SHAP-based explainability.

Explainability status: **COMPLETED**

Feature importance describes model behavior and does not
establish a causal relationship between sensor measurements
and engine failure.

## 9. Model Persistence

The complete fitted notebook pipeline is available at:

`models/best_model.joblib`

SHA-256:

`20a3a2727ef8c4d433dc4ea9412f90265a665f9f076556f570ce9d662101715b`

Supporting files:

- `models/model_metadata.json`
- `models/model_signature.json`
- `models/model_manifest.json`

Load serialized models only from trusted sources and
verify the registered artifact checksum.

## 10. Reproducibility

The project preserves the random seed, model parameters,
cross-validation policy and runtime dependency versions.

Remote workflow results may differ slightly because of
environmental or numerical differences.

Notebook and remote workflow results are recorded
separately.

## 11. Operational Limitations

The selected model provides moderate discrimination.

It should be used as a maintenance decision-support
prototype, not as an autonomous safety-critical system.
