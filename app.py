"""Spam Email Classifier - Streamlit Application."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Spam Email Classifier", layout="wide")


@st.cache_resource
def train_spam_model() -> Pipeline:
    samples = [
        ("Congratulations! You won a free cash prize. Click here now to claim.", 1),
        ("URGENT: Your bank account is suspended. Verify password immediately.", 1),
        ("Limited time offer! Buy cheap meds online with 90% discount.", 1),
        ("Win a brand new iPhone today, reply with your credit card details.", 1),
        ("Exclusive deal just for you, claim your bonus gift card now.", 1),
        ("Hi team, please find attached the Q3 project status report.", 0),
        ("Can we reschedule tomorrow's standup meeting to 10:30 AM?", 0),
        ("Your monthly cloud invoice is ready for review in the billing portal.", 0),
        ("Thanks for sending the updated dataset. I will review it this afternoon.", 0),
        ("Lunch at the cafeteria around 1 PM today?", 0),
    ]
    texts = [s[0] for s in samples]
    labels = [s[1] for s in samples]
    pipe = Pipeline([
        ("vec", CountVectorizer(stop_words="english")),
        ("clf", MultinomialNB()),
    ])
    pipe.fit(texts, labels)
    return pipe


model = train_spam_model()

with st.sidebar:
    st.header("Spam Email Classifier")
    st.write("Multinomial Naive Bayes text classifier trained on spam and ham email patterns.")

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
