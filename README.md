# Spam Email Classifier - Naive Bayes NLP Pipeline

## About Project

Spam Email Classifier trains a `TfidfVectorizer` + `MultinomialNB` pipeline on the real **5,574-message** SMS/Email Spam Collection dataset (`data/spam.tsv`) using a stratified 80/20 train-test split.

The Streamlit interface displays live test accuracy and F1 score in the sidebar and classifies any pasted email or message with Ham/Spam probabilities.

## Key Features

- **label:** Ground-truth class (`ham` vs `spam`).
- **text:** Raw message subject and body text.
- **tfidf_features:** Unigram TF-IDF matrix with English stop-word removal.

## Potential Applications

- Real-time email and SMS spam filtering.
- Benchmarking probabilistic text classification pipelines.

## Learning Objectives

- Train and evaluate `TfidfVectorizer` + `MultinomialNB` on a real 5,574-row text corpus.
- Surface calibrated class probabilities interactively in Streamlit.

## Project Characteristics

- **Rows:** 5,574 labeled messages (`data/spam.tsv`)
- **Format:** TSV (`label`, `text`)
- **Domain:** Natural Language Processing and Email Security

This project is structured for reproducible exploration and clean deployment on Streamlit Community Cloud.

## Live App

[https://anand0295-spam-email-app-x3h8d6.streamlit.app/](https://anand0295-spam-email-app-x3h8d6.streamlit.app/)
