# Customer Churn Prediction — Machine Learning Project

Helwan National University · Faculty of Computers & IT · Fall 2026/2027

Predict which telecom customers are about to cancel (churn = 1) so the business can act early.
**Problem type:** binary classification. **Dataset:** IBM Telco Customer Churn (7,043 customers, 21 columns).

## Team & notebooks

Every notebook is **self-contained** (loads, cleans, prepares the data itself, then trains, tunes and evaluates). No notebook imports anything from another.

| Member | Notebook | Content | Branch |
|---|---|---|---|
| Mohab   | `notebooks/01_EDA_Preprocessing_Comparison_Mohab.ipynb` | EDA, cleaning report, all 4 models compared, best-model choice | `mohab` |
| Malak   | `notebooks/02_Logistic_Regression_Malak.ipynb` | Logistic Regression + GridSearchCV | `malak` |
| Mostafa | `notebooks/03_Decision_Tree_Mostafa.ipynb` | Decision Tree + GridSearchCV | `mostafa` |
| Habiba  | `notebooks/04_Naive_Bayes_Habiba.ipynb` | Gaussian Naive Bayes + GridSearchCV | `habiba` |
| Hager   | `notebooks/05_SVM_Hager.ipynb` | Support Vector Machine + GridSearchCV | `hager` |
| Malak   | `notebooks/06_Bonus_Advanced_Models_Malak.ipynb` + `app/app.py` | Bonus: upgraded tree models + GUI | `malak` |

## Pipeline (same in every notebook)

1. Clean: `TotalCharges` text → number (blanks → NaN), remove duplicates, drop `customerID`, `Churn` Yes/No → 1/0
2. Stratified 80/20 train/test split (before any fitting → no data leakage)
3. Outliers: IQR capping (limits from the training set)
4. Missing values: median / most frequent · Encoding: One-Hot · Scaling: StandardScaler
5. Class imbalance (~26 % churn): SMOTE inside an `imblearn` Pipeline (training folds only)
6. GridSearchCV, 5-fold stratified CV, scored by F1
7. Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC + confusion matrix + ROC curve

## Bonus

**B1 – Newer model versions** (`notebooks/06_Bonus_Advanced_Models_Malak.ipynb`): Random Forest, Gradient Boosting,
HistGradientBoosting and XGBoost, tuned with GridSearchCV and compared against the basic Decision Tree (CART).
The last section saves the final pipeline to `models/churn_model.joblib`.

**B2 – Simple GUI** (`app/app.py`, Streamlit): fill in a customer's details → churn probability, risk level and suggested action.
```bash
# 1) run notebook 06 once (creates models/churn_model.joblib)
# 2) from the repo root:
streamlit run app/app.py
```

## Run

```bash
pip install -r requirements.txt
jupyter notebook
```
Put the CSV in `data/` (see `data/README.md`), or let the notebook download it. Works in Google Colab too.

## Git workflow

```bash
git clone <repo-url> && cd churn-prediction
git checkout -b <your-name>            # e.g. malak
# run your notebook, write your conclusion
git add notebooks/<your-notebook>.ipynb
git commit -m "Add <model> notebook"
git push -u origin <your-name>         # then open a Pull Request into main
```
