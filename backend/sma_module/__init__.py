"""
Social Media Analytics (SMA) and Garage Reputation Intelligence Module.
Provides NLP text preprocessing, TF-IDF + Logistic Regression sentiment classification,
garage reputation scoring, customer satisfaction analytics, and keyword extraction.
"""

from backend.sma_module.dataset_loader import ReviewDatasetManager, get_review_manager
from backend.sma_module.keyword_analysis import extract_keywords_from_reviews
from backend.sma_module.preprocessing import clean_review_text, tokenize_and_filter
from backend.sma_module.reputation_score import calculate_garage_reputation
from backend.sma_module.sentiment_model import SentimentModel, get_sentiment_model
from backend.sma_module.service import SMAService, get_sma_service

__all__ = [
    "clean_review_text",
    "tokenize_and_filter",
    "SentimentModel",
    "get_sentiment_model",
    "extract_keywords_from_reviews",
    "calculate_garage_reputation",
    "ReviewDatasetManager",
    "get_review_manager",
    "SMAService",
    "get_sma_service",
]
