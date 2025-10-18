import streamlit as st
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# -------------------------------------------------
# Load model from Hugging Face Hub
# -------------------------------------------------
MODEL_ID = "mirko-doljanica/distilbert-imdb-sentiment"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    return pipeline("text-classification", model=model, tokenizer=tokenizer, return_all_scores=True)

sentiment_analyzer = load_model()

# -------------------------------------------------
# Streamlit UI
# -------------------------------------------------
st.set_page_config(page_title="IMDb Sentiment Classifier (DistilBERT)", page_icon="🎬", layout="centered")
st.title("🎬 IMDb Sentiment Classifier (DistilBERT)")
st.write("Type a review or upload a CSV. The model is fine-tuned on IMDb reviews.")

# -------------------------------------------------
# Single review analysis
# -------------------------------------------------
st.subheader("🔎 Single review")
review = st.text_area("Write/paste a movie review", height=150)

if st.button("Predict sentiment"):
    if review.strip():
        result = sentiment_analyzer(review)[0]
        # Find label with highest score
        best = max(result, key=lambda x: x['score'])
        label = "Positive 😀" if best['label'] == "LABEL_1" else "Negative 😞"
        st.success(f"Prediction: **{label}** (confidence: {best['score']:.2f})")
    else:
        st.warning("Please enter a review first.")

# -------------------------------------------------
# CSV batch analysis
# -------------------------------------------------
st.subheader("📁 CSV Upload (optional)")
uploaded_file = st.file_uploader("Upload a CSV with a 'text' column", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    if "text" not in df.columns:
        st.error("CSV must contain a column named 'text'")
    else:
        st.info("Analyzing sentiment for each row...")
        results = sentiment_analyzer(list(df["text"].values))
        sentiments = [
            "Positive 😀" if max(r, key=lambda x: x['score'])['label'] == "LABEL_1" else "Negative 😞"
            for r in results
        ]
        scores = [max(r, key=lambda x: x['score'])['score'] for r in results]
        df["sentiment"] = sentiments
        df["confidence"] = scores
        st.dataframe(df)

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download results CSV", data=csv, file_name="sentiment_results.csv", mime="text/csv")