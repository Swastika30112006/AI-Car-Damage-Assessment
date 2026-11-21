"""
Text Preprocessing and Tokenization for Social Media Analytics (SMA).
Provides domain-adapted text cleaning, negation preservation, and stop-word filtering
tailored for automotive repair reviews and social media feedback.
"""

import re
import string
from typing import List, Set

# Negation words that must NOT be removed as stop-words because they invert sentiment
NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "neither", "nor", "hardly", "scarcely",
    "barely", "doesn't", "didn't", "wasn't", "won't", "wouldn't",
    "cannot", "can't", "couldn't", "shouldn't", "isn't", "aren't",
    "without", "poor", "bad", "worst", "unacceptable", "overcharged"
}

# Standard English stop-words excluding sentiment-bearing and negation tokens
BASE_STOP_WORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "more", "most", "my",
    "myself", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "with", "would", "you", "your",
    "yours", "yourself", "yourselves"
} - NEGATION_WORDS


def clean_review_text(raw_text: str) -> str:
    """
    Cleans raw review text from social media or customer review portals.
    - Lowers case.
    - Strips URLs and hyper-links.
    - Normalizes user mentions (@user) and hashtags (#tag).
    - Removes excessive whitespace and special characters while preserving punctuation that separates clauses.
    """
    if not raw_text or not isinstance(raw_text, str):
        return ""

    text = raw_text.lower().strip()

    # 1. Remove URLs (http://, https://, www.)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # 2. Normalize social media handles (@username) and hashtags (#denting)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)

    # 3. Expand common contractions to preserve negation tokens
    contractions = {
        r"won\'t": "will not",
        r"can\'t": "cannot",
        r"n\'t": " not",
        r"\'re": " are",
        r"\'s": " is",
        r"\'d": " would",
        r"\'ll": " will",
        r"\'t": " not",
        r"\'ve": " have",
        r"\'m": " am",
    }
    for pattern, replacement in contractions.items():
        text = re.sub(pattern, replacement, text)

    # 4. Remove punctuation except intra-word hyphens
    text = re.sub(r"[^\w\s-]", " ", text)

    # 5. Collapse duplicate whitespaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize_and_filter(text: str) -> List[str]:
    """
    Tokenizes cleaned text into word tokens and filters non-negation stop-words.
    """
    cleaned = clean_review_text(text)
    tokens = cleaned.split()
    filtered = [token for token in tokens if len(token) > 1 and token not in BASE_STOP_WORDS]
    return filtered


def preprocess_for_tfidf(text: str) -> str:
    """
    Prepares raw text for TF-IDF vectorization: cleans and rejoins filtered tokens.
    """
    tokens = tokenize_and_filter(text)
    return " ".join(tokens)
