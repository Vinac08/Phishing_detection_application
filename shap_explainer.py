import shap
import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD

NUM_SHAP_COMPONENTS = 50  

def get_shap_explanation(model_pipeline, shap_background_data, email_text, feature_pipeline_for_shap):
    # Extract the preprocessor from the feature pipeline
    preprocessor = feature_pipeline_for_shap

    # Prepare the input for SHAP explanation
    X_input = pd.DataFrame({'text': [email_text]})
    X_input_transformed = preprocessor.transform(X_input)

    # Handle sparse vs. dense background data for TruncatedSVD
    if hasattr(shap_background_data, 'tocsr'):
        shap_background_dense = shap_background_data.toarray() # Convert sparse to dense
    else:
        shap_background_dense = shap_background_data # Already dense

    
   
    if shap_background_dense.shape[1] > NUM_SHAP_COMPONENTS:
        svd = TruncatedSVD(n_components=NUM_SHAP_COMPONENTS, random_state=42)
        # Fit SVD on background data and transform both background and current input
        svd.fit(shap_background_dense)
        shap_background_reduced = svd.transform(shap_background_dense)
        X_input_reduced = svd.transform(X_input_transformed)
    else:
        svd = None # No SVD applied
        shap_background_reduced = shap_background_dense
        X_input_reduced = X_input_transformed
    
    # Get feature names from the preprocessor
    feature_names = []
    # TF-IDF features
    if 'tfidf' in preprocessor.named_transformers_:
        tfidf_vectorizer = preprocessor.named_transformers_['tfidf']
        feature_names.extend(tfidf_vectorizer.get_feature_names_out())
    
    # Handcrafted features
    if 'handcrafted' in preprocessor.named_transformers_:
        
        handcrafted_pipeline = preprocessor.named_transformers_['handcrafted']
        handcrafted_features_extractor = handcrafted_pipeline.named_steps['extract']
       
        handcrafted_feature_names = [
            'char_count', 'word_count', 'url_count', 'email_count', 'phone_count',
            'exclamation_count', 'question_count', 'exclamation_ratio',
            'digit_ratio', 'uppercase_ratio', 'keyword_count', 'keyword_ratio',
            'has_urgency_words', 'has_action_words', 'has_money_words',
            'avg_word_length', 'consecutive_caps', 'repeated_chars'
        ]
        feature_names.extend(handcrafted_feature_names)

    
    def model_predict_proba_wrapper(transformed_input):
        
        classifier = model_pipeline.named_steps['model']
        return classifier.predict_proba(transformed_input)
    
    
    explainer = shap.KernelExplainer(model_predict_proba_wrapper, shap_background_reduced)
    
    # Calculate SHAP values for the input email
    shap_values = explainer.shap_values(X_input_reduced)


    if isinstance(shap_values, list):
        shap_values_class_1 = shap_values[1] # Assuming class 1 is 'phishing'
    else:
        shap_values_class_1 = shap_values

    

    if svd is not None:
       
        explanation_output = "Top SHAP components (due to dimensionality reduction):\n"
        feature_labels = [f"Component {i+1}" for i in range(NUM_SHAP_COMPONENTS)]
    else:
        explanation_output = "Top SHAP features (direct interpretation):\n"
        feature_labels = feature_names

    # Summarize SHAP values
    feature_shap_values = pd.Series(shap_values_class_1[0], index=feature_labels)
    top_positive_shap = feature_shap_values.nlargest(5)
    top_negative_shap = feature_shap_values.nsmallest(5)

    explanation_output += "\nFactors increasing phishing likelihood (positive SHAP values):\n"
    for feature, value in top_positive_shap.items():
        explanation_output += f"- {feature}: {value:.3f}\n"

    explanation_output += "\nFactors decreasing phishing likelihood (negative SHAP values):\n"
    for feature, value in top_negative_shap.items():
        explanation_output += f"- {feature}: {value:.3f}\n"

    return explanation_output

