"""
train_model.py
Train the TF-IDF + Logistic Regression classifier and save artifacts.

Usage:
    python train_model.py
"""

import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocess_module import preprocess_text


def train():
    # ── 1. Load dataset ──────────────────────────────────────────────────────
    if not os.path.exists("dataset.csv"):
        print("dataset.csv not found. Generating it now...")
        import generate_dataset  # noqa: F401

    df = pd.read_csv("dataset.csv")
    print(f"Loaded {len(df)} samples  |  label distribution:\n{df['label'].value_counts()}\n")

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    print("Preprocessing text...")
    df["cleaned_text"] = df["description"].apply(preprocess_text)

    # ── 3. TF-IDF vectorization ───────────────────────────────────────────────
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = tfidf.fit_transform(df["cleaned_text"])
    y = df["label"]

    # ── 4. Train / test split ─────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── 5. Train model ────────────────────────────────────────────────────────
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    model.fit(X_train, y_train)

    # ── 6. Evaluate ───────────────────────────────────────────────────────────
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"\nTest Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test, pred, target_names=["Non-Eco-Friendly", "Eco-Friendly"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, pred))

    # ── 7. Save artifacts ─────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    joblib.dump(tfidf,  "models/tfidf_vectorizer.pkl")
    joblib.dump(model,  "models/eco_friendly_model.pkl")
    print("\nArtifacts saved to models/")


if __name__ == "__main__":
    train()
