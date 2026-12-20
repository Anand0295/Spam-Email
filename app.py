"""Spam Email Classifier - Trained on 5,574 Real Labeled Messages."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Spam Email Classifier", layout="wide")

DATA_PATH = Path(__file__).resolve().parent / "data" / "spam.tsv"


@st.cache_resource
def train_spam_model() -> tuple[Pipeline, dict]:
    df = pd.read_csv(DATA_PATH, sep="\t", names=["label", "text"])
    df["target"] = (df["label"] == "spam").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )
    pipe = Pipeline([
        ("vec", TfidfVectorizer(stop_words="english")),
        ("clf", MultinomialNB(alpha=0.2)),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    metrics = {
        "rows": len(df),
        "accuracy": round(float(accuracy_score(y_test, preds)) * 100.0, 2),
        "f1": round(float(f1_score(y_test, preds)) * 100.0, 2),
    }
    return pipe, metrics


model, stats = train_spam_model()

with st.sidebar:
    st.header("Spam Email Classifier")
    st.metric("Training Corpus", f"{stats['rows']:,} messages")
    st.metric("Test Accuracy", f"{stats['accuracy']}%")
    st.metric("Test F1 Score", f"{stats['f1']}%")

st.title("Spam Email Classifier")

with st.container(border=True):
    email_text = st.text_area(
        "Email Subject and Body",
        height=160,
        value="URGENT: Claim your free reward bonus now before your account expires!",
    )
    if st.button("Classify Email", type="primary"):
        pred = int(model.predict([email_text])[0])
        probs = model.predict_proba([email_text])[0]
        c1, c2 = st.columns(2)
        c1.metric("Classification", "SPAM" if pred == 1 else "HAM (Legitimate)")
        c2.metric("Spam Probability", f"{probs[1] * 100:.1f}%")

        st.dataframe(
            pd.DataFrame([
                {"Class": "Ham", "Probability (%)": round(float(probs[0]) * 100, 2)},
                {"Class": "Spam", "Probability (%)": round(float(probs[1]) * 100, 2)},
            ]),
            use_container_width=True,
            hide_index=True,
        )
