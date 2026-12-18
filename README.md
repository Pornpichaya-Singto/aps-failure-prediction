# APS Failure Prediction (Scania Trucks)

Predicting failures of the Air Pressure System (APS) in heavy Scania trucks from sensor data, with a focus on **minimizing business cost** rather than just accuracy.

Built with **PySpark on Databricks** and compared three models: Logistic Regression, Random Forest, and LightGBM.

> Team project (university coursework).

## Problem

Missing a real APS failure is far more expensive than an unnecessary inspection, so models are judged by the dataset's official cost function:

```
Total Cost = 10 × False Positives + 500 × False Negatives
```

## Data

[APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) (UCI Machine Learning Repository). The data is not included in this repo. Download it and update `path_train` / `path_test` in the notebook.

| Set | Rows | Features | Failures (positive) |
|---|---|---|---|
| Train | 60,000 | 170 (anonymized) | 1,000 (≈1.7%) |
| Test | 16,000 | 170 | 375 |

## Approach

1. **Load & clean (PySpark):** parsed `na` as null and cast all features to numeric.
2. **Feature filtering:** dropped 7 columns with more than 70% missing values and 1 constant column, leaving **162 features**.
3. **Split:** 80/20 train/validation split with a fixed seed, saved as Delta tables so results are reproducible.
4. **Class imbalance:** weighted the failure class by **59.7×** (ratio of negatives to positives).
5. **Models:**
   - Logistic Regression and Random Forest with Spark ML pipelines (median imputer, assembler, scaler)
   - LightGBM with native NaN handling and early stopping
6. **Threshold tuning:** chose each model's decision threshold on the validation set to minimize total cost, then applied it unchanged to the test set.
7. **Experiments (RQ3):** compared LightGBM with and without class weights, and native NaN handling vs. median imputation.

## Results

### Validation set (threshold tuned for minimum cost)

| Model | Threshold | Recall | Precision | ROC-AUC | Total Cost |
|---|---|---|---|---|---|
| Logistic Regression | 0.32 | 0.972 | 0.281 | 0.988 | 8,240 |
| Random Forest | 0.14 | 0.976 | 0.278 | 0.989 | 7,840 |
| **LightGBM** | 0.009 | 0.967 | 0.394 | **0.996** | **6,640** |

### Test set (thresholds from validation)

| Model | Recall | Precision | ROC-AUC | FN | FP | Total Cost |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.960 | 0.360 | 0.988 | 15 | 641 | 13,910 |
| Random Forest | 0.981 | 0.361 | 0.990 | 7 | 651 | **10,010** |
| LightGBM | 0.952 | 0.495 | **0.996** | 18 | 364 | 12,640 |

LightGBM had the best validation cost and the highest ROC-AUC, but Random Forest generalized to the lowest cost on the test set.

### Effect of threshold tuning, class weights and imputation (LightGBM, test set)

| Experiment | Cost @ 0.5 | Cost @ tuned threshold |
|---|---|---|
| A: class weight + native NaN | 29,040 | 12,640 |
| B: no weight + native NaN | 53,220 | 12,350 |
| C: class weight + median impute | 21,960 | 12,510 |
| D: no weight + median impute | 58,250 | 10,300 |

**Key takeaway:** tuning the decision threshold on validation mattered far more than any other choice. It cut the test cost by 43% to 82% across all four setups, and once the threshold was tuned, the four setups landed in a narrow range (10,300 to 12,640).

![RQ3](figures/rq3_class_imbalance_cost.png)

### More figures

| | |
|---|---|
| ![Confusion matrix](figures/confusion_matrix_test.png) | ![ROC](figures/roc_curve_test.png) |
| ![Cost vs threshold](figures/cost_vs_threshold_val.png) | ![Feature importance](figures/feature_importance.png) |

Six features appear in the top 15 of both LightGBM and Random Forest: `aq_000`, `bj_000`, `bt_000`, `ci_000`, `ck_000`, `dn_000`.

## Repository structure

```
├── notebooks/
│   └── APS_Failure_Prediction.ipynb   # full pipeline with outputs
├── figures/                           # charts exported from the notebook
├── requirements.txt
└── README.md
```

## How to run

The notebook was written for **Databricks** (it uses `spark`, `display()` and Unity Catalog volumes/tables).

1. Upload the two CSV files to a Databricks volume.
2. Update `path_train`, `path_test` and `FIG_DIR` in the notebook.
3. Run all cells. LightGBM is installed in the first cell.

To run locally, install `requirements.txt`, create a `SparkSession`, replace `display()` with `print()`, and replace `saveAsTable` with local Parquet files.

## Tech stack

Python · PySpark (Spark ML) · Databricks · LightGBM · scikit-learn · pandas · matplotlib
