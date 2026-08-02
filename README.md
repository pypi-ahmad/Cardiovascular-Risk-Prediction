# Cardiovascular Risk Prediction

This repository contains exploratory notebooks for binary tabular classification: predicting `TenYearCHD`, the 10-year coronary-heart-disease outcome. It is not a time-series forecasting problem. `id` is an identifier, not a predictor.

## Dataset

The notebooks use the Framingham-style cardiovascular dataset (3,390 rows, 17 columns). A reproducible public mirror is downloaded by the TabFM tutorial:

`https://raw.githubusercontent.com/Navjotkhatri/CARDIOVASCULAR-RISK-PREDICTION/main/data_cardiovascular_risk.csv`

Expected SHA-256: `7c945071a9ba398d2e55c695186a78f32646e5fa17128e28944946d35783bc9f`.

## Notebooks

- [TabFM tutorial](tutorial/tabfm_cardiovascular_risk_prediction.ipynb) — extensive EDA, leakage-safe preprocessing, TabFM integration, supervised baselines, ROC/PR/calibration plots, and metrics.
- [TabFM CUDA PR-AUC benchmark](tutorial/tabfm_gpu_pr_auc_benchmark.ipynb) — executed GPU benchmark with the 32-context TabFM ensemble and the comparable baseline ranking.
- `TeamColab_CardiovascularRiskPrediction.ipynb`
- `IndividualColab_CardiovascularRiskPrediction_ipynb.ipynb`
- `IndividualColabAshi_CardiovascularRiskPrediction.ipynb`
- `AshiIndividualColab_CardiovascularRiskPrediction.ipynb`

The four legacy notebooks were executed through portable temporary copies. Google Drive mounts and notebook-only installation commands were commented in those copies, and their hardcoded Drive paths were redirected to the verified dataset. The originals remain unchanged.

## PR-AUC benchmark

[`tutorial/pr_auc_benchmark.py`](tutorial/pr_auc_benchmark.py) uses one untouched 20% stratified test split (678 rows). Model selection uses five-fold stratified cross-validation on the training portion, PR-AUC is the primary ranking metric, probabilities are sigmoid-calibrated, and the recall-oriented threshold is selected from training-only out-of-fold predictions by maximizing F2.

| Rank | Model | Test PR-AUC (95% bootstrap CI) | ROC-AUC | Recall at F2 threshold | F2 | Threshold |
|---:|---|---|---:|---:|---:|---:|
| 1 | TabFM Ensemble (CUDA) | 0.3194 (0.2453–0.4123) | 0.7013 | 0.4804 | 0.4375 | 0.125 |
| 2 | Logistic Regression | 0.3185 (0.2440–0.4088) | 0.7091 | 0.7255 | 0.5211 | 0.120 |
| 3 | CatBoost | 0.2820 (0.2138–0.3688) | 0.6749 | 0.8725 | 0.4989 | 0.085 |
| 4 | XGBoost | 0.2757 (0.2084–0.3654) | 0.6779 | 0.8627 | 0.4983 | 0.080 |
| 5 | Random Forest | 0.2667 (0.2064–0.3548) | 0.6810 | 0.8431 | 0.5174 | 0.090 |

TabFM has the best PR-AUC by 0.0009, but the confidence intervals overlap. Logistic Regression has the stronger ROC-AUC, recall, and F2 score, so it remains the recommended screening model for this holdout. The older Colab notebook scores are not ranked here because they use different splits, SMOTE/resampling, and sometimes train-set reporting.

## TabFM notes

TabFM is a zero-shot/in-context foundation model for tabular data. The benchmark ran `TabFMClassifier.ensemble` on the RTX 4060 CUDA GPU with 32 context estimators, square-root feature crosses/SVD features, and Platt calibration. The 8 GB GPU requires a bounded 100-row context and disables NNLS blending because TabFM does not support NNLS with a row cap. Check the TabFM repository and model-card license terms before commercial or clinical use.

## Reproduction

```powershell
uv venv .venv --python 3.13.13
uv pip install --python .venv\Scripts\python.exe torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv\Scripts\python.exe jupyter nbconvert pandas numpy matplotlib seaborn scikit-learn xgboost catboost tabfm statsmodels missingno prettytable shap scikit-plot imbalanced-learn
.venv\Scripts\python.exe tutorial\pr_auc_benchmark.py
.venv\Scripts\python.exe run_notebooks.py
```

`run_notebooks.py` writes only to `D:\AI\tmp_cardiovascular_notebook_runs` and executes portable copies of the four legacy notebooks.
