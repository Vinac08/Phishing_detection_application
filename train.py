# train.py
# Trains multiple models, picks best by Val F1, saves final pipeline to models/model.joblib

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

from data_preprocessing import (
    load_split, load_full_dataset, prepare_data_for_training,
    build_feature_pipeline, split_single_dataset
)

# ---------- helper: version-safe calibrated SVM ----------
def make_calibrated_svm():
    """Return CalibratedClassifierCV(SVM) that works on both old/new sklearn."""
    base_svm = SVC(kernel="linear", probability=False, class_weight="balanced", random_state=42)
    try:
       
        return CalibratedClassifierCV(estimator=base_svm, cv=5, method="isotonic")
    except TypeError:
      
        return CalibratedClassifierCV(base_estimator=base_svm, cv=5, method="isotonic")

# -------- Load dataset (pre-split if exists) --------
try:
    train_df = load_split('train')
    val_df   = load_split('validation')
    test_df  = load_split('test')
except FileNotFoundError:
    print("⚠ No pre-split datasets found. Loading full dataset...")
    full_df = load_full_dataset().drop(columns=['Unnamed: 0'], errors='ignore')
    train_df, val_df, test_df = split_single_dataset(full_df)
    os.makedirs('data', exist_ok=True)
    train_df.to_csv('data/train.csv', index=False)
    val_df.to_csv('data/validation.csv', index=False)
    test_df.to_csv('data/test.csv', index=False)

# -------- Prepare data --------
X_train, X_val, X_test, y_train, y_val, y_test = prepare_data_for_training(
    train_df, val_df, test_df, text_column='text', target_column='label_num'
)
y_train = y_train.astype(int); y_val = y_val.astype(int); y_test = y_test.astype(int)

# -------- Features --------
feature_pipeline = build_feature_pipeline()
feature_pipeline.fit(X_train, y_train)
X_train_t = feature_pipeline.transform(X_train)
X_val_t   = feature_pipeline.transform(X_val)
X_test_t  = feature_pipeline.transform(X_test)

# -------- Models --------
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, solver='liblinear', class_weight='balanced', random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=10, class_weight='balanced', random_state=42
    ),
    "SVM": SVC(
        kernel='linear', probability=True, class_weight='balanced', random_state=42
    ),
    # Calibrated probabilities for nicer risk %
    "Calibrated SVM": make_calibrated_svm(),
    "Hybrid_Ensemble_VotingClassifier": VotingClassifier(
        estimators=[
            ('lr', LogisticRegression(max_iter=2000, solver='liblinear', class_weight='balanced', random_state=42)),
            ('dt', DecisionTreeClassifier(max_depth=10, class_weight='balanced', random_state=42)),
            ('svm', SVC(kernel='linear', probability=True, class_weight='balanced', random_state=42)),
        ],
        voting='soft',
        weights=[0.2, 0.2, 0.6]
    ),
}

results = []

# -------- Train & evaluate --------
for name, model in models.items():
    print(f"\n🚀 Training {name}...")
    model.fit(X_train_t, y_train)

    
    val_preds = model.predict(X_val_t)
    val_acc  = accuracy_score(y_val, val_preds)
    val_prec = precision_score(y_val, val_preds, zero_division=0)
    val_rec  = recall_score(y_val, val_preds, zero_division=0)
    val_f1   = f1_score(y_val, val_preds, zero_division=0)

    
    test_preds = model.predict(X_test_t)
    test_acc  = accuracy_score(y_test, test_preds)
    test_prec = precision_score(y_test, test_preds, zero_division=0)
    test_rec  = recall_score(y_test, test_preds, zero_division=0)
    test_f1   = f1_score(y_test, test_preds, zero_division=0)

    print(f"\n📊 {name} - Validation Results:")
    print(classification_report(y_val, val_preds, digits=3, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(y_val, val_preds))

    print(f"\n📊 {name} - Test Results:")
    print(classification_report(y_test, test_preds, digits=3, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(y_test, test_preds))

    results.append({
        "Model": name,
        "Val Accuracy": val_acc, "Val Precision": val_prec, "Val Recall": val_rec, "Val F1": val_f1,
        "Test Accuracy": test_acc, "Test Precision": test_prec, "Test Recall": test_rec, "Test F1": test_f1,
    })

results_df = pd.DataFrame(results)
print("\n📊 Model Comparison:"); print(results_df)

# -------- Save best pipeline --------
best_row = results_df.sort_values(by="Val F1", ascending=False).iloc[0]
best_model_name = best_row["Model"]; best_model = models[best_model_name]
print(f"\n🏆 Best model selected: {best_model_name}")

final_pipeline = Pipeline([
    ("features", feature_pipeline),
    ("model", best_model)
])
final_pipeline.fit(X_train, y_train)  # fit end-to-end on raw text df

os.makedirs('models', exist_ok=True)
joblib.dump(final_pipeline, os.path.join('models', 'model.joblib'))
results_df.to_csv(os.path.join("models", "model_comparison.csv"), index=False)
print("✅ Final pipeline saved: models/model.joblib")
print("✅ Results saved: models/model_comparison.csv")

# (Optional) small SHAP background sample from transformed features
num_samples_for_shap = min(200, X_train_t.shape[0])
rng = np.random.default_rng(42)
sample_idx = rng.choice(X_train_t.shape[0], size=num_samples_for_shap, replace=False)
sampled = X_train_t[sample_idx, :]
shap_bg = sampled.toarray() if hasattr(sampled, "toarray") else np.asarray(sampled)
joblib.dump(shap_bg, os.path.join('models', 'shap_background_data.pkl'))
print("✅ SHAP background saved: models/shap_background_data.pkl")
