import pandas as pd
import numpy as np
import re
import os
import html
from typing import Iterable, List, Union

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load Pre-split or Full Dataset
def load_split(split_name: str) -> pd.DataFrame:
    file_path = f"data/{split_name}.csv"
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        print(f"✅ Loaded {split_name} split: {len(df)} samples")
        return df
    else:
        raise FileNotFoundError(f"❌ Dataset file not found: {file_path}")

def load_full_dataset() -> pd.DataFrame:
    """Load dataset from data/ folder, detect CSV or Excel automatically."""
    if not os.path.isdir("data"):
        raise FileNotFoundError("❌ 'data/' folder not found.")
    for file in os.listdir("data"):
        p = os.path.join("data", file)
        if file.lower().endswith(".csv"):
            print(f"📄 Loading CSV file: {file}")
            return pd.read_csv(p)
        if file.lower().endswith((".xlsx", ".xls")):
            print(f"📊 Loading Excel file: {file}")
            return pd.read_excel(p)
    raise FileNotFoundError("❌ No CSV or Excel dataset found in 'data/' folder.")

# Clean Email Text

def clean_text(text: Union[str, float]) -> str:
    if pd.isna(text) or not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)                                   # strip HTML tags
    text = re.sub(r'http[s]?://\S+', ' URL_PLACEHOLDER ', text)            # URLs
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.\w+\b',            # emails
                  ' EMAIL_PLACEHOLDER ', text)
    text = re.sub(r'\b\+?\d[\d\s\-()]{7,}\b', ' PHONE_PLACEHOLDER ', text) # phones (loose)
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()


# Handcrafted Features

class HandcraftedFeatures(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.phishing_keywords = [
            'urgent','immediate','act now','limited time','expires','deadline',
            'verify','confirm','update','suspended','locked','restricted',
            'click here','download','attachment','winner','congratulations',
            'free','bonus','gift','prize','cash','money','reward',
            'security','alert','warning','problem','issue','unauthorized',
            'login','password','account','bank','credit card','ssn',
            'social security','irs','tax','refund','payment','invoice'
        ]

    def fit(self, X, y=None):
        return self

    def _to_text_list(self, X: Union[pd.Series, pd.DataFrame, np.ndarray, List[str]]) -> List[str]:
        # Ensure we always have a 1-D list of strings
        if isinstance(X, pd.DataFrame):
            if X.shape[1] == 1:
                X = X.iloc[:, 0]
            else:
                X = X.astype(str).agg(" ".join, axis=1)
        if isinstance(X, (pd.Series, np.ndarray)):
            X = np.ravel(X).tolist()
        return [x if isinstance(x, str) else "" for x in X]

    def transform(self, X):
        texts = self._to_text_list(X)
        rows = []
        for text in texts:
            t = text if isinstance(text, str) else ""
            t_lower = t.lower()

            char_count = len(t)
            words = t.split()
            word_count = len(words)
            url_count = t.count('URL_PLACEHOLDER')
            email_count = t.count('EMAIL_PLACEHOLDER')
            phone_count = t.count('PHONE_PLACEHOLDER')
            exclamations = t.count('!')
            questions = t.count('?')
            digit_ratio = (sum(c.isdigit() for c in t) / max(char_count, 1))
            uppercase_ratio = (sum(c.isupper() for c in t) / max(char_count, 1))
            keyword_count = sum(k in t_lower for k in self.phishing_keywords)
            keyword_ratio = keyword_count / max(word_count, 1)
            has_urgency = int(any(w in t_lower for w in ['urgent','immediate','asap','quickly']))
            has_action  = int(any(w in t_lower for w in ['click','download','verify','confirm']))
            has_money   = int(any(w in t_lower for w in ['free','money','cash','prize','winner']))
            avg_word_len = (sum(len(w) for w in words) / max(word_count, 1)) if word_count else 0.0
            consecutive_caps = len(re.findall(r'\b[A-Z]{3,}\b', t))
            repeated_chars = len(re.findall(r'(.)\1{2,}', t))

            rows.append([
                char_count, word_count, url_count, email_count, phone_count,
                exclamations, questions, digit_ratio, uppercase_ratio,
                keyword_count, keyword_ratio, has_urgency, has_action,
                has_money, avg_word_len, consecutive_caps, repeated_chars
            ])

        # Return CSR sparse so ColumnTransformer can stack with TF-IDF
        return csr_matrix(np.asarray(rows, dtype=float))

# Build Feature Pipeline
def build_feature_pipeline() -> ColumnTransformer:
    tfidf_params = {
        'max_features': 10000,          # give the model more signal than 1000
        'ngram_range': (1, 2),
        'min_df': 2,
        'max_df': 0.95,
        'stop_words': 'english',
        'sublinear_tf': True,
        'norm': 'l2'
    }

    preprocessor = ColumnTransformer(
        transformers=[
            ('tfidf', TfidfVectorizer(**tfidf_params), 'text'),
            ('handcrafted', Pipeline([
                ('extract', HandcraftedFeatures()),
                ('scale', StandardScaler(with_mean=False))  # sparse-safe
            ]), 'text')
        ],
        remainder='drop',
        sparse_threshold=0.3   # keep output sparse if mostly sparse
    )
    return preprocessor

# Prepare Data for Training
def prepare_data_for_training(train_df, val_df, test_df,
                              text_column='text', target_column='label_num'):
    # Ensure required columns exist
    for name, df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        if text_column not in df.columns:
            raise KeyError(f"Column '{text_column}' missing in {name} set.")
        if target_column not in df.columns:
            raise KeyError(f"Column '{target_column}' missing in {name} set.")

    # Clean text
    for df in [train_df, val_df, test_df]:
        df['text'] = df[text_column].apply(clean_text)

    X_train, y_train = train_df[['text']], train_df[target_column].astype(int)
    X_val,   y_val   = val_df[['text']],   val_df[target_column].astype(int)
    X_test,  y_test  = test_df[['text']],  test_df[target_column].astype(int)

    print(f"📊 Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"📈 Class balance - Train: {y_train.mean():.3f}, Val: {y_val.mean():.3f}, Test: {y_test.mean():.3f}")
    return X_train, X_val, X_test, y_train, y_val, y_test

# Split Dataset
def split_single_dataset(df, text_column='text', target_column='label_num', random_state=42):
    if target_column not in df.columns:
        raise KeyError(f"'{target_column}' not found in dataframe.")
    train_df, temp_df = train_test_split(
        df, test_size=0.3, random_state=random_state, stratify=df[target_column]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=random_state, stratify=temp_df[target_column]
    )
    return train_df, val_df, test_df

# Main Script (demo fit so you can sanity-check)
if __name__ == "__main__":
    try:
        train_df = load_split('train')
        val_df   = load_split('validation')
        test_df  = load_split('test')
    except FileNotFoundError:
        print("⚠ No pre-split datasets found. Loading full dataset...")
        full_df = load_full_dataset()
        # Drop common junk columns if present
        full_df = full_df.drop(columns=['Unnamed: 0'], errors='ignore')
        train_df, val_df, test_df = split_single_dataset(full_df)

        os.makedirs('data', exist_ok=True)
        train_df.to_csv('data/train.csv', index=False)
        val_df.to_csv('data/validation.csv', index=False)
        test_df.to_csv('data/test.csv', index=False)

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data_for_training(
        train_df, val_df, test_df, text_column='text', target_column='label_num'
    )

    feature_pipeline = build_feature_pipeline()
    print("✅ Feature pipeline created successfully!")

    # Optional: quick model to verify the pipeline works end-to-end
    clf = Pipeline([
        ('prep', feature_pipeline),
        ('logreg', LogisticRegression(max_iter=2000, class_weight='balanced'))
    ])

    print("⏳ Fitting quick model (demo)…")
    clf.fit(X_train, y_train)
    print(f"✅ Demo fit OK. Val accuracy: {clf.score(X_val, y_val):.3f}")
