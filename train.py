import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, roc_auc_score
from scipy.sparse import hstack, csr_matrix

# ================================================
# SAME CLASSES AS APP.PY — DO NOT CHANGE!
# ================================================

class NumericFeatureExtractor(BaseEstimator, TransformerMixin):
    RED_FLAGS = [
        "work from home", "earn money", "no experience", "guaranteed",
        "unlimited income", "weekly pay", "be your own boss",
        "easy money", "click here", "apply now", "urgent", "make money fast",
        "no degree", "no qualification", "part time earning", "extra income",
        "passive income", "investment required", "pay to work"
    ]
    def fit(self, X, y=None): return self
    def transform(self, X):
        rows = []
        for _, row in X.iterrows():
            text  = str(row.get("text", ""))
            words = text.split()
            rows.append([
                len(text), len(words),
                np.mean([len(w) for w in words]) if words else 0,
                text.count("!"),
                sum(1 for c in text if c.isupper()) / (len(text) + 1),
                sum(p in text.lower() for p in self.RED_FLAGS),
                1 if str(row.get("benefits",        "")).strip() not in ["", "nan"] else 0,
                1 if str(row.get("company_profile", "")).strip() not in ["", "nan"] else 0,
                1 if str(row.get("requirements",    "")).strip() not in ["", "nan"] else 0,
                1 if str(row.get("salary_range",    "")).strip() not in ["", "nan"] else 0,
            ])
        return np.array(rows)
    def get_feature_names(self):
        return ["text_length","word_count","avg_word_length","exclamation_count",
                "caps_ratio","red_flag_count","has_benefits","has_company_profile",
                "has_requirements","has_salary_range"]


class SparseNumericCombiner(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.tfidf   = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.num_ext = NumericFeatureExtractor()
        self.scaler  = StandardScaler()
    def fit(self, X, y=None):
        self.tfidf.fit(X["text"])
        self.scaler.fit(self.num_ext.fit_transform(X))
        return self
    def transform(self, X):
        return hstack([
            self.tfidf.transform(X["text"]),
            csr_matrix(self.scaler.transform(self.num_ext.transform(X)))
        ])


# ================================================
# 1. LOAD DATA
# ================================================
print("Loading dataset...")
df = pd.read_csv("fake_job_postings.csv")
print("Total records:", len(df))

# ================================================
# 2. PREPARE DATA
# ================================================
df["text"] = (
    df.get("title",       pd.Series([""] * len(df))).fillna("") + " " +
    df.get("description", pd.Series([""] * len(df))).fillna("")
)

for col in ["benefits", "company_profile", "requirements", "salary_range"]:
    if col not in df.columns:
        df[col] = ""
    else:
        df[col] = df[col].fillna("")

X = df[["text", "benefits", "company_profile", "requirements", "salary_range"]].copy()
y = df["fraudulent"]

print("Real jobs:", int((y == 0).sum()))
print("Fake jobs:", int(y.sum()))

# ================================================
# 3. TRAIN TEST SPLIT
# ================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ================================================
# 4. PIPELINE — Same as app.py
# ================================================
pipeline = Pipeline([
    ("features", SparseNumericCombiner()),
    ("model",    RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1
                ))
])

# ================================================
# 5. TRAIN
# ================================================
print("\nTraining Random Forest — please wait 2-3 minutes...")
pipeline.fit(X_train, y_train)
print("Training complete!")

# ================================================
# 6. EVALUATE
# ================================================
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

print("\n===== MODEL PERFORMANCE =====")
print(classification_report(y_test, y_pred))
print("Accuracy  :", round(accuracy_score(y_test, y_pred)  * 100, 2), "%")
print("Precision :", round(precision_score(y_test, y_pred) * 100, 2), "%")
print("Recall    :", round(recall_score(y_test, y_pred)    * 100, 2), "%")
print("F1 Score  :", round(f1_score(y_test, y_pred)        * 100, 2), "%")
print("ROC AUC   :", round(roc_auc_score(y_test, y_prob)   * 100, 2), "%")

# ================================================
# 7. SAVE
# ================================================
ml_stats = {
    "accuracy":      round(accuracy_score(y_test, y_pred)  * 100, 2),
    "precision":     round(precision_score(y_test, y_pred) * 100, 2),
    "recall":        round(recall_score(y_test, y_pred)    * 100, 2),
    "f1":            round(f1_score(y_test, y_pred)        * 100, 2),
    "total_samples": len(df),
    "fake_count":    int(y.sum()),
    "real_count":    int((y == 0).sum()),
    "features_used": 5010,
    "n_estimators":  200,
    "test_size":     len(y_test),
}

joblib.dump(pipeline, "fake_job_pipeline.pkl")
joblib.dump(ml_stats, "ml_stats.pkl")

print("\n✅ fake_job_pipeline.pkl SAVED!")
print("✅ ml_stats.pkl SAVED!")
print("\nNow run: streamlit run app.py")