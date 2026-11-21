"""
Keyword Extraction and Frequency Analysis for Social Media Analytics.
Extracts salient positive and negative sentiment keywords and automotive domain n-grams.
"""

from collections import Counter
from typing import Any, Dict, List, Set, Tuple

from backend.sma_module.preprocessing import tokenize_and_filter

# Domain keyword dictionaries for automotive garage feedback
POSITIVE_SEED_WORDS: Set[str] = {
    "flawless", "excellent", "superb", "fast", "prompt", "cashless",
    "seamless", "courteous", "polite", "transparent", "economical",
    "clean", "professional", "perfect", "honest", "glossy", "neat",
    "quick", "expert", "satisfactory", "original", "saved", "recommend",
    "helpful", "top", "great", "smooth", "value", "precision", "restored"
}

NEGATIVE_SEED_WORDS: Set[str] = {
    "delayed", "delay", "overcharged", "expensive", "rude", "poor",
    "peeled", "peeling", "horrible", "terrible", "negligence", "scammed",
    "unacceptable", "unprofessional", "waiting", "carelessness", "damaged",
    "discrepancy", "unhelpful", "mismatch", "dust", "overspray", "slow",
    "crowded", "grease", "footprints", "greasy", "refused", "breakdown"
}


def extract_keywords_from_reviews(
    reviews: List[Dict[str, Any]],
    top_k: int = 10,
) -> Dict[str, List[Tuple[str, int]]]:
    """
    Extracts top positive and negative keywords based on sentiment labels and word frequencies.

    Args:
        reviews: List of review dictionaries containing 'review_text' and 'sentiment'.
        top_k: Maximum number of top keywords to return per category.

    Returns:
        Dict with 'positiveKeywords' and 'negativeKeywords', each a list of [word, frequency].
    """
    pos_tokens: List[str] = []
    neg_tokens: List[str] = []

    for rev in reviews:
        text = rev.get("review_text", "")
        sentiment = rev.get("sentiment", "").lower().strip()
        tokens = tokenize_and_filter(text)

        if sentiment == "positive":
            for t in tokens:
                if t in POSITIVE_SEED_WORDS or (len(t) > 4 and t not in NEGATIVE_SEED_WORDS):
                    pos_tokens.append(t)
        elif sentiment == "negative":
            for t in tokens:
                if t in NEGATIVE_SEED_WORDS or (len(t) > 4 and t not in POSITIVE_SEED_WORDS):
                    neg_tokens.append(t)
        else:  # Neutral
            # Count towards respective bins if matching seed words directly
            for t in tokens:
                if t in POSITIVE_SEED_WORDS:
                    pos_tokens.append(t)
                elif t in NEGATIVE_SEED_WORDS:
                    neg_tokens.append(t)

    pos_counts = Counter(pos_tokens).most_common(top_k)
    neg_counts = Counter(neg_tokens).most_common(top_k)

    return {
        "positiveKeywords": [{"word": word, "count": count} for word, count in pos_counts],
        "negativeKeywords": [{"word": word, "count": count} for word, count in neg_counts],
    }
