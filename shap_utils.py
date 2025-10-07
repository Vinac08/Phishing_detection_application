
import numpy as np
import pandas as pd
import shap
import scipy.sparse as sp

# ===== Display settings you can tweak =====
NSAMPLES = 300           
TOP_POS = 5              
TOP_NEG = 5              
DISPLAY_ONLY_TFIDF = True 
MIN_TOKEN_LEN = 3         

# Fallback handcrafted names 
DEFAULT_HANDCRAFTED_NAMES = [
    "char_count", "word_count", "url_count", "email_count", "phone_count",
    "exclamation_count", "question_count", "exclamation_ratio",
    "digit_ratio", "uppercase_ratio", "keyword_count", "keyword_ratio",
    "has_urgency_words", "has_action_words", "has_money_words",
    "avg_word_length", "consecutive_caps", "repeated_chars"
]

def _to_dense(X):
    return X.toarray() if sp.issparse(X) else np.asarray(X)

def _get_feature_names_and_splits(preprocessor):
    """
    Returns:
      feature_names (list[str])
      n_tfidf (int): number of tf-idf features (to separate from handcrafted)
    """
    names = []
    n_tfidf = 0

    # TF-IDF block
    if "tfidf" in preprocessor.named_transformers_:
        tfidf = preprocessor.named_transformers_["tfidf"]
        try:
            tfidf_names = list(tfidf.get_feature_names_out())
        except Exception:
            tfidf_names = list(tfidf.get_feature_names())
        # Basic hygiene: drop very short tokens like "na"
        tfidf_names = [t for t in tfidf_names if len(t) >= MIN_TOKEN_LEN]
        names.extend(tfidf_names)
        n_tfidf = len(tfidf_names)

    # Handcrafted block
    if "handcrafted" in preprocessor.named_transformers_:
        h_pipe = preprocessor.named_transformers_["handcrafted"]
        extractor = None
        if hasattr(h_pipe, "named_steps") and "extract" in h_pipe.named_steps:
            extractor = h_pipe.named_steps["extract"]

        if extractor is not None and hasattr(extractor, "feature_names_"):
            names.extend(list(extractor.feature_names_))
        else:
            names.extend(DEFAULT_HANDCRAFTED_NAMES)

    return names, n_tfidf

def get_shap_explanation(model_pipeline, shap_background_data, email_text, feature_pipeline_for_shap):
    """
    Explain a single email using SHAP.
    Inputs:
      - model_pipeline: full pipeline with steps ['features', 'model']
      - shap_background_data: background matrix already in feature space (same as 'features' output)
      - email_text: raw email string
      - feature_pipeline_for_shap: the 'features' ColumnTransformer
    Returns:
      - explanation_md: markdown string for Streamlit
      - pairs_for_plot: list of (feature, shap_value) for quick plotting (positives+negatives)
      - df_pos: DataFrame of top positive contributors
      - df_neg: DataFrame of top negative contributors
    """
    # 1) Transform the input
    X_input_df = pd.DataFrame({"text": [email_text]})
    X_transformed = feature_pipeline_for_shap.transform(X_input_df)

    # 2) Dense matrices for KernelExplainer
    X_bg = _to_dense(shap_background_data)
    X_in = _to_dense(X_transformed)

    # 3) Prediction fn works on *feature vectors* (classifier step only)
    clf = model_pipeline.named_steps["model"]
    if hasattr(clf, "predict_proba"):
        predict_fn = lambda Z: clf.predict_proba(Z)[:, 1]  # score for phishing class (1)
    else:
        predict_fn = lambda Z: clf.decision_function(Z)

    explainer = shap.KernelExplainer(predict_fn, X_bg)

    # 4) Compute SHAP values
    shap_vals = explainer.shap_values(X_in, nsamples=NSAMPLES)
    phi = shap_vals[0] if isinstance(shap_vals, (list, tuple)) else shap_vals
    if phi.ndim > 1:
        phi = phi[0]  # (n_features,)

    # 5) Feature names (+ separation between tfidf & handcrafted)
    feature_names_all, n_tfidf = _get_feature_names_and_splits(feature_pipeline_for_shap)

    # Align lengths just in case
    n = min(len(phi), len(feature_names_all))
    phi = phi[:n]
    feature_names_all = feature_names_all[:n]

    # Optionally show only tf-idf tokens to users (clearer)
    if DISPLAY_ONLY_TFIDF and n_tfidf > 0:
        mask = np.arange(n) < n_tfidf
        phi = phi[mask]
        feature_names = [feature_names_all[i] for i in np.where(mask)[0]]
    else:
        feature_names = feature_names_all

    # 6) Rank positives and negatives separately for a balanced view
    order = np.argsort(np.abs(phi))[::-1]
    pos_idx = [i for i in order if phi[i] > 0][:TOP_POS]
    neg_idx = [i for i in order if phi[i] < 0][:TOP_NEG]

    pos_pairs = [(feature_names[i], float(phi[i])) for i in pos_idx]
    neg_pairs = [(feature_names[i], float(phi[i])) for i in neg_idx]

    # For plotting, combine and keep order by absolute value
    pairs_for_plot = pos_pairs + neg_pairs
    pairs_for_plot.sort(key=lambda x: abs(x[1]))

    # 7) User-friendly markdown + tables
    md_lines = []
    md_lines.append("**Top SHAP features (how they influenced the _Phishing_ score):**\n")

    if pos_pairs:
        md_lines.append("**Positive — increase phishing likelihood (↑):**")
        for name, val in pos_pairs:
            md_lines.append(f"- `{name}`: +{val:.4f}")
    else:
        md_lines.append("**Positive — increase phishing likelihood (↑):**")
        md_lines.append("- (none)")

    md_lines.append("")  # blank line

    if neg_pairs:
        md_lines.append("**Negative — decrease phishing likelihood (↓):**")
        for name, val in neg_pairs:
            md_lines.append(f"- `{name}`: {val:.4f}")
    else:
        md_lines.append("**Negative — decrease phishing likelihood (↓):**")
        md_lines.append("- (none)")

    # DataFrames for nice Streamlit tables
    df_pos = pd.DataFrame(pos_pairs, columns=["Feature", "SHAP (↑ phishing)"])
    df_neg = pd.DataFrame(neg_pairs, columns=["Feature", "SHAP (↓ phishing)"])

    return "\n".join(md_lines), pairs_for_plot, df_pos, df_neg
