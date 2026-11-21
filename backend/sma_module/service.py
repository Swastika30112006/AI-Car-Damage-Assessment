"""
High-Level Social Media Analytics (SMA) Service Coordinator.
Orchestrates NLP sentiment inference, garage reputation analysis,
and system-wide visual analytics dashboard generation.
"""

from typing import Any, Dict, List, Optional

from backend.sma_module.dataset_loader import get_review_manager
from backend.sma_module.keyword_analysis import extract_keywords_from_reviews
from backend.sma_module.reputation_score import calculate_garage_reputation
from backend.sma_module.sentiment_model import get_sentiment_model


class SMAService:
    """Facade for Social Media Analytics and Garage Reputation Intelligence."""

    def __init__(self):
        self.model = get_sentiment_model()
        self.manager = get_review_manager()

    def analyze_single_text(self, text: str) -> Dict[str, Any]:
        """Classifies sentiment of arbitrary user-submitted text in real time."""
        return self.model.predict_sentiment(text)

    def get_garage_reputation(
        self,
        garage_id: str,
        garage_name: Optional[str] = None,
        baseline_rating: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Calculates reputation analytics and review sentiment for a specific garage."""
        reviews = self.manager.get_reviews_by_garage(garage_id)
        effective_name = garage_name or (reviews[0]["garage_name"] if reviews else garage_id)
        return calculate_garage_reputation(
            garage_id=garage_id,
            garage_name=effective_name,
            reviews=reviews,
            baseline_rating=baseline_rating,
        )

    def enrich_garages_with_sentiment(
        self,
        garages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Decorates a list of garages with their SMA sentiment profile,
        reputation score, and customer satisfaction metrics.
        """
        enriched = []
        for g in garages:
            item = dict(g)
            gid = item.get("id", "")
            gname = item.get("name", "")
            rating = item.get("rating")

            rep = self.get_garage_reputation(gid, gname, rating)
            item["smaSentiment"] = rep
            item["customerSentiment"] = {
                "hasReviewData": rep.get("hasReviewData", False),
                "overallSentiment": rep.get("overallSentiment", "Unrated"),
                "positivePct": rep.get("positivePct", 0.0),
                "neutralPct": rep.get("neutralPct", 0.0),
                "negativePct": rep.get("negativePct", 0.0),
                "totalReviews": rep.get("totalReviews", 0),
            }
            item["reputationScore"] = rep.get("reputationScore")
            item["csatScore"] = rep.get("customerSatisfactionScore")
            item["sentimentBadge"] = rep.get("sentimentBadge", "Unrated")

            enriched.append(item)
        return enriched

    def get_dashboard_analytics(self) -> Dict[str, Any]:
        """
        Generates comprehensive visual analytics data for the SMA Dashboard:
        Sentiment distribution, keyword frequency, CSAT, garage comparisons,
        and model test evaluation metrics.
        """
        all_revs = self.manager.get_all_reviews()
        total = len(all_revs)

        pos_count = sum(1 for r in all_revs if r.get("sentiment") == "positive")
        neg_count = sum(1 for r in all_revs if r.get("sentiment") == "negative")
        neu_count = sum(1 for r in all_revs if r.get("sentiment") == "neutral")

        pos_pct = round((pos_count / total) * 100.0, 1) if total > 0 else 0.0
        neg_pct = round((neg_count / total) * 100.0, 1) if total > 0 else 0.0
        neu_pct = round((neu_count / total) * 100.0, 1) if total > 0 else 0.0

        csat = round(((pos_count + (0.5 * neu_count)) / total) * 100.0, 1) if total > 0 else 0.0
        nss = round(pos_pct - neg_pct, 1)

        # Global keywords
        kw_data = extract_keywords_from_reviews(all_revs, top_k=10)

        # Garage-wise comparison
        garage_map: Dict[str, List[Dict[str, Any]]] = {}
        for r in all_revs:
            gid = r.get("garage_id", "other")
            if gid not in garage_map:
                garage_map[gid] = []
            garage_map[gid].append(r)

        garage_comparisons = []
        for gid, r_list in garage_map.items():
            gname = r_list[0].get("garage_name", gid)
            rep = calculate_garage_reputation(gid, gname, r_list)
            garage_comparisons.append({
                "garageId": gid,
                "garageName": gname,
                "reviewCount": rep["totalReviews"],
                "positivePct": rep["positivePct"],
                "negativePct": rep["negativePct"],
                "neutralPct": rep["neutralPct"],
                "csatScore": rep["customerSatisfactionScore"],
                "reputationScore": rep["reputationScore"],
                "overallSentiment": rep["overallSentiment"],
            })

        # Sort garage comparisons by CSAT descending
        garage_comparisons.sort(key=lambda x: (x["csatScore"] or 0), reverse=True)

        return {
            "summary": {
                "totalReviewsAnalyzed": total,
                "positiveCount": pos_count,
                "negativeCount": neg_count,
                "neutralCount": neu_count,
                "positivePct": pos_pct,
                "negativePct": neg_pct,
                "neutralPct": neu_pct,
                "customerSatisfactionScore": csat,
                "netSentimentScore": nss,
                "overallReputationHealth": "Strong & Healthy" if csat >= 70 else "Moderate" if csat >= 50 else "Critical",
            },
            "sentimentDistribution": [
                {"name": "Positive", "value": pos_count, "pct": pos_pct, "color": "#10b981"},
                {"name": "Negative", "value": neg_count, "pct": neg_pct, "color": "#ef4444"},
                {"name": "Neutral", "value": neu_count, "pct": neu_pct, "color": "#f59e0b"},
            ],
            "keywords": kw_data,
            "garageComparisons": garage_comparisons,
            "recentReviews": [
                {
                    "reviewId": r.get("review_id"),
                    "garageName": r.get("garage_name"),
                    "text": r.get("review_text"),
                    "sentiment": r.get("sentiment"),
                    "rating": r.get("rating"),
                    "source": r.get("source"),
                    "createdAt": r.get("created_at"),
                }
                for r in all_revs[-8:]
            ],
            "modelEvaluation": self.model.get_evaluation_metrics(),
        }

    def add_review(
        self,
        garage_id: str,
        garage_name: str,
        review_text: str,
        rating: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Adds a manual review with real-time NLP sentiment tagging."""
        return self.manager.add_review(
            garage_id=garage_id,
            garage_name=garage_name,
            review_text=review_text,
            rating=rating,
        )

    def upload_reviews_csv(
        self,
        file_bytes: bytes,
        default_garage_id: str = "custom_upload",
    ) -> Dict[str, Any]:
        """Ingests a CSV review file uploaded by user/surveyor."""
        return self.manager.ingest_csv_bytes(file_bytes, default_garage_id)


_global_sma_service: Optional[SMAService] = None


def get_sma_service() -> SMAService:
    """Returns singleton instance of SMAService."""
    global _global_sma_service
    if _global_sma_service is None:
        _global_sma_service = SMAService()
    return _global_sma_service
