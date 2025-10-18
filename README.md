# Sentiment Analysis (DistilBERT on IMDb)

Fine-tuned DistilBERT for binary movie review sentiment. Includes a Streamlit app for interactive predictions.

## 📦 Model Weights
To keep this repo small, trained weights are hosted on the Hugging Face Hub:

**Model:** https://huggingface.co/mirko-doljanica/distilbert-imdb-sentiment

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("mirko-doljanica/distilbert-imdb-sentiment")
model = AutoModelForSequenceClassification.from_pretrained("mirko-doljanica/distilbert-imdb-sentiment")