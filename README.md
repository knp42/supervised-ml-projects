# 🎯 Supervised Machine Learning — Practice Projects

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-apps-FF4B4B?logo=streamlit&logoColor=white)

> Classic classification problems worked end-to-end, from raw data to model comparison and interpretation, plus deployed ML apps.

## 📁 Projects at a glance

| # | Project | Task | Models | Notebook |
|---|---|---|---|---|
| 1 | Heart Disease Prediction | Binary classification | LogReg · Random Forest · SVM | [open](01-heart-disease/heart_disease_prediction.ipynb) |
| 2 | Titanic Survival Prediction | Binary classification | LogReg · Random Forest · SVM | [open](02-titanic-survival/titanic_survival_prediction.ipynb) |
| 3 | Wine Quality Classification | Multiclass + class imbalance | LogReg · Random Forest · SVM · SMOTE | [open](03-wine-quality/wine_quality_classification.ipynb) |
| 4 | Credit Card Fraud Detection app | Imbalanced classification + XAI | XGBoost · SHAP · FastAPI · Streamlit | [open](02_Credit_Card_Fraud_Detection.ipynb) |

## 🚀 Deployed apps

The files below stay at the root of the repository because the deployed apps load them from here.

| App | Files |
|---|---|
| 🛡️ Credit card fraud detection | `ui_fraud.py` (Streamlit) · `app_fraud.py` (FastAPI) · `fraud_model.pkl` · `requirements_fraud.txt` · [details](FRAUD_DETECTION_APP.md) |
| 🛒 E-commerce recommender | `ui.py` (Streamlit) · `app1.py` (FastAPI) · `recommender_model.pkl` · `requirements.txt` |
| 📊 Sales dashboard | `app.py` (Streamlit) · also in [Tableau-de-Bord-des-Ventes](https://github.com/knp42/Tableau-de-Bord-des-Ventes) |

## 🗂️ Repository structure

```
supervised-ml-projects/
├── 01-heart-disease/
├── 02-titanic-survival/
├── 03-wine-quality/
├── 02_Credit_Card_Fraud_Detection.ipynb   # fraud model training
├── app.py, app1.py, app_fraud.py          # apps (kept at root for deployment)
├── ui.py, ui_fraud.py
├── fraud_model.pkl, recommender_model.pkl
└── requirements*.txt
```

## 📖 Project details


### 1. Heart Disease Prediction
📂 [`01-heart-disease/`](01-heart-disease/)

Binary classification predicting the presence of heart disease from clinical features (UCI Heart Disease dataset, via `ucimlrepo`).

- **Preprocessing:** missing value imputation (`SimpleImputer`), feature scaling (`StandardScaler`)
- **Target handling:** binarized the original multiclass target (severity 0–4) into disease / no disease
- **Models compared:** Logistic Regression, Random Forest, SVM
- **Evaluation:** Accuracy, F1-score, ROC-AUC, Confusion Matrix, 5-fold Cross-Validation, ROC curve comparison

### 2. Titanic Survival Prediction
📂 [`02-titanic-survival/`](02-titanic-survival/)

Binary classification predicting passenger survival (Titanic dataset, via `seaborn`).

- **Preprocessing:** separate imputation strategies for numeric (mean) vs categorical (most frequent) features, one-hot encoding
- **Data leakage check:** identified and removed the `alive` column (a direct duplicate of the target) and redundant encoded columns (`class`, `who`, `adult_male`, `embark_town`, `deck`)
- **Models compared:** Logistic Regression, Random Forest, SVM
- **Evaluation:** same metrics as above, plus Random Forest feature importance analysis
- **Key finding:** `fare` and `pclass` are correlated (r = -0.55), which explains why `fare` ranks above `pclass` in feature importance despite both representing socio-economic status

### 3. Wine Quality Classification
📂 [`03-wine-quality/`](03-wine-quality/) · in-depth version: [wine_quality-ml-supervised-projects-](https://github.com/knp42/wine_quality-ml-supervised-projects-)

Multiclass classification (6 classes, quality scores 3–8) predicting wine quality from physicochemical features (UCI Wine Quality dataset).

- **Preprocessing:** no missing values, all-numeric features — feature scaling only, stratified train/test split (`stratify=y`) to preserve class proportions across a severely imbalanced target
- **Multiclass-adapted metrics:** `f1_score(average='weighted')`, `roc_auc_score(multi_class='ovr')` instead of the binary defaults
- **Models compared:** Logistic Regression, Random Forest, SVM — Random Forest won across all metrics
- **Class imbalance investigation:** 82% of samples fall into just 2 of 6 classes (quality 5–6), with the rarest class (quality 3) having only 10 total samples. Systematically tested and compared three mitigation strategies:
  1. **Hyperparameter tuning** (`GridSearchCV`) — minimal impact (F1 ~0.660 → ~0.660)
  2. **`class_weight='balanced'`** — no meaningful improvement on minority classes
  3. **SMOTE oversampling** — best result (F1 = 0.671), improved detection on moderately rare classes (4, 7), but still failed on the most extreme minority class (quality 3, only 8 real training samples)
- **Key finding:** class regrouping (3/6 categories) was tested and rejected — grouping classes 5+6 into "medium" still left 82.5% of data in one bucket, proving the regrouping only relabels the imbalance rather than resolving it. No resampling or weighting technique can compensate for a genuine lack of real data in the rarest class.

## 🛠️ Methodology (applied to all projects)

1. Exploratory Data Analysis (EDA)
2. Data cleaning & missing value imputation
3. Categorical encoding (where applicable)
4. Feature scaling
5. Train/test split (stratified for imbalanced targets)
6. Model training (Logistic Regression, Random Forest, SVM)
7. Evaluation (Accuracy, F1, ROC-AUC, Confusion Matrix) — adapted for binary or multiclass
8. 5-fold Cross-Validation for robust comparison
9. ROC curve visualization
10. Feature importance / model interpretation
11. Hyperparameter tuning (`GridSearchCV`)
12. Class imbalance handling (`class_weight`, SMOTE) — where relevant

## 💡 Key takeaways

- A single train/test split can give overly optimistic (or just noisy) results — cross-validation gives a more honest performance estimate, especially on smaller datasets.
- Feature importance can be misleading when features are correlated (collinearity) — always sanity-check surprising rankings against domain knowledge.
- False negatives matter differently depending on context: a missed diagnosis in a medical dataset is actionable and consequential, while a misclassification on a historical dataset like Titanic is not — the reasoning still transfers to real deployment scenarios.
- Overall accuracy can mask complete failure on minority classes — always inspect the confusion matrix per class, not just the aggregate score.
- Hyperparameter tuning, class weighting, and oversampling (SMOTE) each address imbalance differently, and none can substitute for a genuine lack of real data in an extremely rare class.

## 🔗 Related repositories

- [unsupervised-ml-projects](https://github.com/knp42/unsupervised-ml-projects): customer segmentation, fraud anomaly detection, topic modeling
- [wine_quality-ml-supervised-projects-](https://github.com/knp42/wine_quality-ml-supervised-projects-): in-depth class imbalance study
- [Tableau-de-Bord-des-Ventes](https://github.com/knp42/Tableau-de-Bord-des-Ventes): Streamlit sales dashboard

## 🛠️ Tools

Python · pandas · scikit-learn · imbalanced-learn · XGBoost · SHAP · FastAPI · Streamlit · matplotlib · seaborn

## 👤 Author

**Paulareine Kenfack**, Skills Improv (data career training). Feedback and suggestions welcome!
