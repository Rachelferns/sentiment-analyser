from transformers import pipeline

# Load models
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

summarizer = pipeline("summarization")

# Input
text = input("Enter your text: ")

# Sentiment
result = sentiment_pipeline(text)
label = result[0]['label']
score = result[0]['score']

print("\nSentiment:", label)
print("Confidence:", round(score, 2))

# Summary
summary = summarizer(text, max_length=50, min_length=20, do_sample=False)
print("\nSummary:", summary[0]['summary_text'])

from collections import Counter
import re

words = re.findall(r'\w+', text.lower())
common = Counter(words).most_common(5)

print("Keywords:", [word for word, _ in common])
