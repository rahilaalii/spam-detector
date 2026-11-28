import re
import joblib
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩")


def clean_text(text):
    # SAME cleaning as in the notebook
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in text.split() if w not in ENGLISH_STOP_WORDS]
    return " ".join(words)


@st.cache_resource
def load_files():
    model = joblib.load("spam_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    return model, tfidf


model, tfidf = load_files()

st.title("📩 SMS Spam Detection")
st.write("Type or paste an SMS message and the model will tell you if it is **Spam** or **Ham** (not spam).")
st.caption("Rahila Ali | SP24-BCS-150 | AIC354 Machine Learning Fundamentals")

message = st.text_area("Enter SMS message:", height=150,
                       placeholder="e.g. Congratulations! You won a free prize. Call now!")

if st.button("Predict"):
    if message.strip() == "":
        st.warning("Please enter a message first.")
    else:
        vec = tfidf.transform([clean_text(message)])
        pred = int(model.predict(vec)[0])

        # confidence (works for models with or without predict_proba)
        if hasattr(model, "predict_proba"):
            conf = float(np.max(model.predict_proba(vec)[0])) * 100
        else:
            score = float(model.decision_function(vec)[0])
            p_spam = 1 / (1 + np.exp(-score))
            conf = (p_spam if pred == 1 else 1 - p_spam) * 100

        if pred == 1:
            st.error(f"🚨 SPAM  (confidence: {conf:.1f}%)")
        else:
            st.success(f"✅ HAM - not spam  (confidence: {conf:.1f}%)")
