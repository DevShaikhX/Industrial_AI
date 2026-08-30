import re
import string
from typing import List

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't",
    "down", "during", "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have",
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself",
    "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is",
    "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours",
    "ourselves", "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should",
    "shouldn't", "so", "some", "such", "than", "that", "that's", "the", "their", "theirs", "them",
    "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't",
    "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's",
    "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't",
    "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves"
}

class TextPreprocessor:
    """Cleans, normalizes, and tokenizes maintenance text reports."""

    def clean_text(self, text: str) -> str:
        """Lowercases text, removes special punctuation and digits, strips whitespace."""
        if not text or not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        # Remove numbers and punctuation
        text = re.sub(r"\d+", "", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        # Remove extra spaces
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize_and_remove_stopwords(self, text: str) -> List[str]:
        """Tokenizes text into words and removes common stopwords."""
        cleaned = self.clean_text(text)
        tokens = cleaned.split()
        filtered_tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
        return filtered_tokens if filtered_tokens else (tokens if tokens else ["report"])

    def preprocess(self, text: str) -> str:
        """Returns clean space-separated preprocessed string ready for TF-IDF."""
        tokens = self.tokenize_and_remove_stopwords(text)
        res = " ".join(tokens)
        return res if res.strip() else "inspection report"
