from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# Load fine-tuned model
model_path = "artifacts/distilbert-imdb"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# Create a sentiment analysis pipeline
sentiment_pipe = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

# Example reviews
examples = [
    "I absolutely loved this movie, it was amazing!",
    "The plot was boring and the acting was terrible.",
    "Not bad, but could have been better."
]

# Predict
for text in examples:
    result = sentiment_pipe(text)[0]
    print(f"Text: {text}\nLabel: {result['label']} (score: {result['score']:.4f})\n")