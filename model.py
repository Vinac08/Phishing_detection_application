# model.py
import os
import sys
import math
import joblib
import pandas as pd


DEFAULT_PRIMARY   = os.path.join("models", "model.joblib")
DEFAULT_FALLBACK  = os.path.join("models", "svm_pipeline.pkl")
MODEL_PATH = DEFAULT_PRIMARY if os.path.exists(DEFAULT_PRIMARY) else DEFAULT_FALLBACK

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "No trained model found. Expected one of:\n"
        f" - {DEFAULT_PRIMARY}\n"
        f" - {DEFAULT_FALLBACK}\n"
        "Train with train.py first, or adjust MODEL_PATH."
    )

print(f"📦 Loading model pipeline from: {MODEL_PATH}")
try:
    model = joblib.load(MODEL_PATH)  
except Exception as e:
    raise RuntimeError(
        f"Failed to load model from {MODEL_PATH}.\n"
        "If the error mentions StandardScaler expecting N features, make sure your "
        "HandcraftedFeatures.transform() returns the EXACT same number/order of features "
        "as when you trained."
    ) from e

print("✅ Model pipeline loaded successfully!")



def _sigmoid(x: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0

def _predict_phish_proba(df: pd.DataFrame) -> float:
    """
    Returns probability the email is phishing (class 1).
    Tries predict_proba; falls back to decision_function -> sigmoid.
    """
    clf = getattr(model, "named_steps", {}).get("model", None)
    est = clf if clf is not None else model

    
    if hasattr(est, "predict_proba"):
        proba = est.predict_proba(model.named_steps["features"].transform(df)) \
                if hasattr(model, "named_steps") and "features" in model.named_steps else est.predict_proba(df)
        
        return float(proba[0, 1])


    if hasattr(est, "decision_function"):
        scores = est.decision_function(
            model.named_steps["features"].transform(df)
        ) if hasattr(model, "named_steps") and "features" in model.named_steps else est.decision_function(df)
        return float(_sigmoid(float(scores[0])))

    
    return 0.5

#  predict one email

def predict_email(email_text: str):
    """
    Predict whether an email is phishing or legitimate.

    Args:
        email_text (str): raw email text

    Returns:
        (label_str, confidence_float) where confidence is P(phishing) in [0,1]
    """

    email_df = pd.DataFrame({"text": [email_text]})

    # Predict label using the full pipeline
    try:
        pred = model.predict(email_df)[0]
    except Exception as e:

        raise RuntimeError(
            "Pipeline .predict() failed. If the error mentions StandardScaler or a "
            "feature count mismatch, ensure your HandcraftedFeatures.transform() returns "
            "the same 18 features in the same order as during training."
        ) from e

    # Confidence (probability of class 1 = phishing)
    try:
        phish_proba = _predict_phish_proba(email_df)
    except Exception:
        phish_proba = 0.5  

    label = "Phishing" if int(pred) == 1 else "Legitimate"
    return label, float(phish_proba)

# -----------------------------
# CLI test
# -----------------------------
if __name__ == "__main__":
    sample_email = (
        "From: Security Team <no-reply@secure-alerts.com>\n"
        "Subject: Immediate action required\n\n"
        "Your account will be locked in 24 hours. Verify now:\n"
        "https://secure-check.example.net\n"
    )
    if len(sys.argv) > 1:
        sample_email = " ".join(sys.argv[1:])
    label, conf = predict_email(sample_email)
    print(f"📝 Email: {sample_email[:120]}{'...' if len(sample_email) > 120 else ''}")
    print(f"🔍 Prediction: {label}")
    print(f"📊 Confidence (P=phishing): {conf:.3f}")
