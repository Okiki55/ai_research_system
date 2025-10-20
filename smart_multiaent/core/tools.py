# core/tools.py

from transformers import pipeline

class NLTools:
    def __init__(self):
        """Initialize lightweight NLP tools using Hugging Face pipelines."""
        print("🔧 Loading NLP tools (summarization, sentiment, etc.)...")
        self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        self.sentiment = pipeline("sentiment-analysis")

    def summarize(self, text, max_length=130, min_length=30):
        """Summarize a given text."""
        summary = self.summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
        return summary[0]["summary_text"]

    def analyze_sentiment(self, text):
        """Get sentiment analysis for text."""
        return self.sentiment(text)[0]

    def keyword_extract(self, text, top_n=5):
        """Basic keyword extraction using TF-IDF-like scoring (can improve later)."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        import numpy as np

        vectorizer = TfidfVectorizer(stop_words='english')
        X = vectorizer.fit_transform([text])
        scores = X.toarray()[0]
        indices = np.argsort(scores)[::-1][:top_n]
        return [vectorizer.get_feature_names_out()[i] for i in indices]
