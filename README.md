# Mice Protein Machine Learning

This project uses the Mice Protein Expression dataset in three ways:

- **Regression:** predict the protein value `DYRK1A_N`.
- **Classification:** predict the eight experimental groups in `class`.
- **Clustering:** discover eight groups without using labels.

## Our Part

The regression and clustering baselines are in `regression.py` and
`clustering.py`. The NumPy implementation is in `from_scratch.py`, and
`compare_models.py` compares it fairly with scikit-learn.

All regression folds keep every measurement from one mouse together. The
regression preprocessing pipeline imputes missing values and scales features
inside each training fold, avoiding leakage.

## Run It

From the repository root:

```bash
pip install -r requirements.txt
python regression.py
python clustering.py
python compare_models.py
python -m unittest test_analysis.py
```

`clustering.py` creates `clustering_pca.png`.

## Checkpoint Results

Regression excludes the three rows where the target itself is missing. The
remaining 1,077 rows are evaluated with five mouse-level folds.

| Model | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Training mean | 0.2242 +/- 0.1184 | 0.1499 +/- 0.0333 | -0.0474 +/- 0.0515 |
| Linear regression | 0.0457 +/- 0.0149 | 0.0277 +/- 0.0034 | 0.9469 +/- 0.0217 |
| NumPy linear regression | 0.0457 +/- 0.0149 | 0.0277 +/- 0.0034 | 0.9469 +/- 0.0217 |

The K-means baseline gives **ARI = 0.1284** and **silhouette = 0.1257**.
The linear regression model is much better than the mean baseline for this
prediction task. The low clustering ARI means that unsupervised K-means does
not closely recover the known experimental groups with this basic setup.

## Beginner Guide

`docs/ML_BEGINNER_GUIDE.docx` explains the dataset, the machine-learning
ideas, the code, the metrics, and how to reproduce the results step by step.

## Important Rules

- Never use `class`, `Genotype`, `Treatment`, `Behavior`, or `MouseID` as protein features.
- Remove `DYRK1A_N` from regression features because it is the target.
- Use `RANDOM_SEED = 42`.
- Report RMSE, MAE, and R² for regression; ARI and silhouette for clustering.
