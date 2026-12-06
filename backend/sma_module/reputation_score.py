"""
Garage Reputation and Customer Sentiment Analytics.
Calculates review sentiment distribution, Customer Satisfaction Score (CSAT),
Net Sentiment Score (NSS), and Composite Reputation Index.
"""

from typing import Any, Dict, List, Optional
from backend.sma_module.keyword_analysis import extract_keywords_from_reviews


def calculate_garage_reputation(
    garage_id: str,
    garage_name: str,
    reviews: List[Dict[str, Any]],
    baseline_rating: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Computes sentiment distribution, CSAT score, reputation index, and salient keywords
    for a given vehicle repair facility.

    Args:
        garage_id: Garage identifier.
        garage_name: Human-readable facility name.
        reviews: List of reviews mapped to this garage.
        baseline_rating: Optional star rating from Google Maps/directory (e.g. 4.3).

    Returns:
        Structured reputation analytics dictionary.
    """
    if not reviews:
        return {
            "garageId": garage_id,
            "garageName": garage_name,
            "hasReviewData": False,
            "totalReviews": 0,
            "positiveCount": 0,
            "negativeCount": 0,
            "neutralCount": 0,
            "positivePct": 0.0,
            "negativePct": 0.0,
            "neutralPct": 0.0,
            "overallSentiment": "No Data",
            "sentimentBadge": "Unrated",
            "customerSatisfactionScore": None,
            "netSentimentScore": None,
            "reputationScore": None,
            "topPositiveKeywords": [],
            "topNegativeKeywords": [],
            "notice": "No social media or review feedback collected for this facility yet.",
        }

    total = len(reviews)
    pos_count = sum(1 for r in reviews if r.get("sentiment") == "positive")
    neg_count = sum(1 for r in reviews if r.get("sentiment") == "negative")
    neu_count = sum(1 for r in reviews if r.get("sentiment") == "neutral")

    pos_pct = round((pos_count / total) * 100.0, 1)
    neg_pct = round((neg_count / total) * 100.0, 1)
    neu_pct = round((neu_count / total) * 100.0, 1)

    # Customer Satisfaction Score (CSAT %): Positive + 0.5 * Neutral
    csat = round(((pos_count + (0.5 * neu_count)) / total) * 100.0, 1)

    # Net Sentiment Score (NSS %): % Positive - % Negative in [-100, +100]
    nss = round(pos_pct - neg_pct, 1)

    # Qualitative sentiment categorization
    if pos_pct >= 65.0:
        overall_sentiment = "Mostly Positive"
        sentiment_badge = "Excellent Reputation"
        sentiment_summary = f"{pos_pct}% positive feedback. Customers consistently commend repair quality and turnaround."
    elif neg_pct >= 40.0:
        overall_sentiment = "Mostly Negative"
        sentiment_badge = "Needs Improvement"
        sentiment_summary = f"{neg_pct}% negative feedback. Frequent concerns reported regarding wait times or communication."
    elif pos_pct >= 45.0:
        overall_sentiment = "Moderately Positive"
        sentiment_badge = "Good Reputation"
        sentiment_summary = f"{pos_pct}% positive feedback. Generally reliable service with balanced customer satisfaction."
    else:
        overall_sentiment = "Mixed / Neutral"
        sentiment_badge = "Mixed Feedback"
        sentiment_summary = f"Mixed customer experiences ({pos_pct}% positive, {neg_pct}% negative)."

    # Composite Reputation Score (0 to 100)
    # Weights CSAT (70%) and baseline rating (30% if available)
    if baseline_rating and isinstance(baseline_rating, (int, float)) and baseline_rating > 0:
        rating_score_100 = (baseline_rating / 5.0) * 100.0
        reputation_score = round((0.70 * csat) + (0.30 * rating_score_100), 1)
    else:
        reputation_score = csat

    # Extract facility-specific keywords
    kw_data = extract_keywords_from_reviews(reviews, top_k=5)

    return {
        "garageId": garage_id,
        "garageName": garage_name,
        "hasReviewData": True,
        "totalReviews": total,
        "positiveCount": pos_count,
        "negativeCount": neg_count,
        "neutralCount": neu_count,
        "positivePct": pos_pct,
        "negativePct": neg_pct,
        "neutralPct": neu_pct,
        "overallSentiment": overall_sentiment,
        "sentimentBadge": sentiment_badge,
        "sentimentSummary": sentiment_summary,
        "customerSatisfactionScore": csat,
        "netSentimentScore": nss,
        "reputationScore": reputation_score,
        "topPositiveKeywords": kw_data["positiveKeywords"],
        "topNegativeKeywords": kw_data["negativeKeywords"],
        "recentReviews": [
            {
                "id": r.get("review_id"),
                "text": r.get("review_text"),
                "sentiment": r.get("sentiment"),
                "rating": r.get("rating"),
                "source": r.get("source", "Customer Review"),
                "createdAt": r.get("created_at"),
            }
            for r in reviews[-5:]  # Return most recent 5
        ],
    }
