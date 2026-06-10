"""
app.py  –  Eco-Friendly Product Classifier (Streamlit UI)
=========================================================
Run with:
    streamlit run app.py
"""

import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from preprocess_module import preprocess_text

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Eco-Friendly Product Classifier",
    page_icon="🌿",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #2e7d32;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        text-align: center;
        color: #555;
        margin-bottom: 1.5rem;
        font-size: 1rem;
    }
    .eco-box {
        background: #e8f5e9;
        border-left: 5px solid #2e7d32;
        border-radius: 8px;
        padding: 1rem 1.4rem;
        margin-top: 1rem;
    }
    .noneco-box {
        background: #fbe9e7;
        border-left: 5px solid #c62828;
        border-radius: 8px;
        padding: 1rem 1.4rem;
        margin-top: 1rem;
    }
    .confidence-text {
        font-size: 0.95rem;
        color: #444;
        margin-top: 0.4rem;
    }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1b5e20;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
    }
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Load model artifacts ──────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    if not os.path.exists("models/eco_friendly_model.pkl"):
        st.warning("Model not found. Training now — please wait...")
        import subprocess
import utils.transport
import utils.session
        subprocess.run(["python", "train_model.py"], check=True)
    tfidf = joblib.load("models/tfidf_vectorizer.pkl")
    model = joblib.load("models/eco_friendly_model.pkl")
    return tfidf, model


@st.cache_data
def load_evaluation_data():
    """Return confusion matrix + classification report from the test split."""
    if not os.path.exists("dataset.csv"):
        return None
    df = pd.read_csv("dataset.csv")
    df["cleaned_text"] = df["description"].apply(preprocess_text)
    tfidf, model = load_artifacts()
    X = tfidf.transform(df["cleaned_text"])
    y = df["label"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test, y_pred,
        target_names=["Non-Eco-Friendly", "Eco-Friendly"],
        output_dict=True,
    )
    acc = accuracy_score(y_test, y_pred)
    return cm, report, acc


def predict(text: str):
    tfidf, model = load_artifacts()
    cleaned = preprocess_text(text)
    vec = tfidf.transform([cleaned])
    label = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0].max()
    return label, prob


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🌿 Eco-Friendly Product Classifier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">This AI-based system classifies products as '
    '<b>Eco-Friendly</b> or <b>Non-Eco-Friendly</b> based on their text description.</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Input section ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📝 Enter Product Description:</div>', unsafe_allow_html=True)
st.caption("Example: *'Reusable bamboo toothbrush with soft bristles, biodegradable packaging'*")

user_input = st.text_area(
    label="Product description",
    placeholder="Type or paste a product description here...",
    height=130,
    label_visibility="collapsed",
)

col1, col2, col3 = st.columns([1, 1, 2])
with col1:
    classify_btn = st.button("🔍 Classify", use_container_width=True, type="primary")
with col2:
    clear_btn = st.button("🗑 Clear", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────────────────────
if classify_btn:
    if len(user_input.strip()) < 5:
        st.warning("⚠️ Please enter a valid product description (at least 5 characters).")
    else:
        with st.spinner("Analysing description..."):
            label, confidence = predict(user_input.strip())

        if label == 1:
            st.markdown(
                f"""<div class="eco-box">
                    <b style="font-size:1.15rem; color:#1b5e20;">✅ This product is Eco-Friendly! Great choice 🌱</b>
                    <div class="confidence-text">Confidence Score: <b>{confidence:.2%}</b></div>
                </div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""<div class="noneco-box">
                    <b style="font-size:1.15rem; color:#b71c1c;">⚠️ This product is Non-Eco-Friendly. Try a sustainable alternative ♻️</b>
                    <div class="confidence-text">Confidence Score: <b>{confidence:.2%}</b></div>
                </div>""",
                unsafe_allow_html=True,
            )

# ── Evaluation report ─────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📊 View Model Evaluation Report"):
    eval_data = load_evaluation_data()
    if eval_data:
        cm, report, acc = eval_data

        st.markdown("**Confusion Matrix (Test Set):**")
        cm_df = pd.DataFrame(
            cm,
            index=["Actual Non-Eco", "Actual Eco"],
            columns=["Predicted Non-Eco", "Predicted Eco"],
        )
        st.dataframe(cm_df, use_container_width=True)

        st.markdown("**Classification Report:**")
        report_df = pd.DataFrame(report).transpose().round(2)
        st.dataframe(report_df, use_container_width=True)

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Accuracy", f"{acc:.2%}")
        col_b.metric("Macro F1", f"{report['macro avg']['f1-score']:.2%}")
        col_c.metric("Weighted F1", f"{report['weighted avg']['f1-score']:.2%}")
    else:
        st.info("Dataset not found. Run generate_dataset.py and train_model.py first.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "🔬 Built with Python · Scikit-learn · NLTK · Streamlit  |  "
    "Summer Internship Project — Devara Sandhya (23691A28E4)"
)
