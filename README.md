# Predictive Maintenance of Automobile Engines

[![Pipeline](https://github.com/ani27051982/predictive-maintenance-aiml-capstone/actions/workflows/pipeline.yml/badge.svg?branch=main)](https://github.com/ani27051982/predictive-maintenance-aiml-capstone/actions/workflows/pipeline.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-experiment%20log-0194E2?logo=mlflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

**Great Learning AIML Capstone, Project 3 · Final submission · Animesh Kumar Dubey**

**Try the app:** [engine-fault-check.streamlit.app](https://engine-fault-check.streamlit.app/). It sleeps when nobody has used it for a while; the button on the page wakes it up.

Six readings from an engine go in. Out comes the probability that the engine is faulty, so a workshop knows which engines to inspect first. Every push to `main` validates the data, prepares it, trains and tests the models, and commits the best one back to this repository, where the app picks it up.

> The interim submission is kept on the [`interim`](https://github.com/ani27051982/predictive-maintenance-aiml-capstone/tree/interim) branch.

## How it fits together

```mermaid
flowchart LR
    A[data/engine_data.csv] --> B[1. Register data]
    B -->|registration-record| C[2. Prepare data]
    C -->|prepared-data| D[3. Train and evaluate]
    D -->|trained-model| E[4. Test app and code]
    E --> F[5. Commit model to main]
    F --> G[(models/best_model.joblib)]
    G --> H[Streamlit app]
    D -.->|mlflow-log| I[MLflow experiment log]
```

The labels on the arrows are workflow artifacts. Each job runs on a fresh machine and downloads what the previous job published. Only the last job may write to the repository.

## Results

Models are chosen on 5-fold cross-validated macro F1. The 3,907 test engines are used only to report the result.

| Model | CV macro F1 | Test macro F1 |
|---|---|---|
| **Random Forest (selected)** | **0.634** | **0.632** |
| XGBoost | 0.631 | 0.634 |
| Decision Tree | 0.615 | 0.616 |
| Gradient Boosting | 0.611 | 0.601 |
| Bagging | 0.605 | 0.603 |
| AdaBoost | 0.603 | 0.597 |
| Always "faulty" (baseline) | 0.387 | 0.387 |

- The model finds 69% of the faulty engines, and 74% of its alerts are right.
- Of the riskiest 10% of engines, 90% are really faulty, against 63% for engines picked at random.
- An engine in the "lower risk" band is not proven healthy: 48% of them were faulty in the test. Scheduled services should stay in place.

## Repository

```
.github/workflows/pipeline.yml   the automated pipeline, five jobs
data/engine_data.csv             dataset supplied by Great Learning
src/config.py                    paths, column names, random seed, cost assumption
src/validate_data.py             1. checks and registers the dataset
src/prepare_data.py              2. cleans the data and splits it 80/20
src/train_model.py               3. tunes six models and logs every trial in MLflow
src/evaluate_model.py            3. test results, ranking, alert level, SHAP
app.py                           Streamlit app
tests/                           tests for the data, the model and the app
models/                          best model and its record, committed by the workflow
reports/                         scores and charts, committed by the workflow
requirements.txt                 libraries for the app
requirements-pipeline.txt        libraries for the app and the pipeline
notebooks/                       executed notebook with the full analysis
```

## Run it yourself

Python 3.13:

```bash
pip install -r requirements-pipeline.txt
python -m src.validate_data
python -m src.prepare_data
python -m src.train_model       # about 6 minutes
python -m src.evaluate_model
python -m pytest --cov --cov-fail-under=99
streamlit run app.py
```

## Limits

The dataset has one reading per engine, with no engine number, time or fault type, so the model judges an engine's condition now and can't say when a part will fail. The cost of a missed fault is an assumption. Check the model on your own engines before you rely on it.
