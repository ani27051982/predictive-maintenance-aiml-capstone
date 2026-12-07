# Dataset Documentation

## 1. Dataset Overview

| Attribute | Value |
|---|---:|
| Total observations | 19,535 |
| Predictive features | 6 |
| Target variables | 1 |
| Normal observations | 7,218 |
| Faulty observations | 12,317 |
| Training observations | 15,628 |
| Holdout observations | 3,907 |

Registered dataset: [`data/engine_data.csv`](../data/engine_data.csv)

## 2. Feature Dictionary

The following names represent the standardized modeling schema.

| Feature | Description | Data Type |
|---|---|---|
| `Engine_RPM` | Engine rotational speed | Numerical |
| `Lub_Oil_Pressure` | Lubricating oil pressure | Numerical |
| `Fuel_Pressure` | Fuel system pressure | Numerical |
| `Coolant_Pressure` | Coolant system pressure | Numerical |
| `Lub_Oil_Temperature` | Lubricating oil temperature | Numerical |
| `Coolant_Temperature` | Coolant temperature | Numerical |

## 3. Target Variable

| Target | Encoded Value | Project Interpretation |
|---|---:|---|
| Normal | 0 | Recorded normal engine condition |
| Faulty | 1 | Recorded faulty engine condition |

The target mapping is the interpretation adopted by this
project. Its operational meaning should be validated
against the original data provider's documentation.

## 4. Data Preparation

- Validate expected columns and target values.
- Standardize source column names.
- Verify missing values and duplicate observations.
- Preserve the six predictive sensor measurements.
- Generate a reproducible stratified 80:20 split.
- Verify source-row and feature-vector isolation.
- Fit preprocessing only on the relevant training partition.

## 5. Dataset Integrity

SHA-256:

`616c7b985ec00e299061f02b11fd866f8eca16b5e8d15d4a61a5fbfd116b8045`

## 6. Data Provenance and Publication

The dataset was supplied for the Great Learning AIML
capstone project.

Public dataset publication permission has been confirmed
by the project author.

No independent dataset license or ownership transfer is
asserted by this repository.

## 7. Limitations

- Pressure measurement units are not independently verified.
- Temperature measurement units are not independently verified.
- Equipment identifiers are unavailable.
- Observation timestamps are unavailable.
- A future failure prediction horizon is unavailable.
- Equipment-level and temporal generalization cannot be established.

The model therefore classifies recorded engine conditions
rather than estimating remaining useful life or a verified
future failure probability.
