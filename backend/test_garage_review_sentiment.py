"""
Automated Test Suite for Garage Review Sentiment Analysis Feature

Tests all required scenarios:
1. TF-IDF + Logistic Regression model loading from disk without retraining.
2. Classification of positive customer reviews.
3. Classification of negative customer reviews.
4. Classification of neutral customer reviews.
5. Handling of missing, empty, and invalid review texts gracefully.
6. Honest garage review aggregation (positive, neutral, negative percentages and counts).
7. Honest handling of garages with no reviews (Unrated / no fake ratings or reviews).
8. API endpoints for review analysis and garage sentiment enrichment.
"""

import sys
from pathlib import Path
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sma_module.sentiment_model import get_sentiment_model, SentimentModel
from sma_module.reputation_score import calculate_garage_reputation
from sma_module.service import SMAService
from sma_module.preprocessing import clean_review_text, preprocess_for_tfidf


class TestGarageReviewSentimentAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = get_sentiment_model()
        cls.service = SMAService()

    def test_model_loaded_and_trained(self):
        """Verifies model is loaded from saved artifacts and ready for inference."""
        self.assertTrue(self.model.is_trained)
        self.assertIsNotNone(self.model.classifier)
        self.assertIsNotNone(self.model.vectorizer)
        metrics = self.model.get_evaluation_metrics()
        self.assertIn("accuracy", metrics)
        self.assertGreaterEqual(metrics["accuracy"], 0.75)
        self.assertIn("macroF1Score", metrics)
        self.assertGreaterEqual(metrics["macroF1Score"], 0.75)

    def test_positive_review_classification(self):
        """Tests that positive customer reviews are classified as positive."""
        positive_reviews = [
            "Flawless dent removal and robotic painting on my Nexon. Fast cashless insurance approval.",
            "Exceptional body repair on my Fortuner. Original pearl white paint match is 100% indistinguishable.",
            "Great customer service, quick turnaround and very polite staff.",
        ]
        for rev in positive_reviews:
            res = self.model.predict_sentiment(rev)
            self.assertEqual(res["sentiment"], "positive", f"Failed for: {rev}")
            self.assertGreaterEqual(res["confidence"], 0.40)
            self.assertIn("positive", res["probabilities"])

    def test_negative_review_classification(self):
        """Tests that negative customer reviews are classified as negative."""
        negative_reviews = [
            "Delayed delivery by two days and they forgot to wash the car after paint booth bake.",
            "Terrible customer service desk. Kept me waiting for 45 minutes just to collect the repair estimate.",
            "Overcharged for minor plastic clip replacements and billing took too long to generate.",
            "Rude service advisor on phone. Did not provide tracking updates for 3 days.",
        ]
        for rev in negative_reviews:
            res = self.model.predict_sentiment(rev)
            self.assertEqual(res["sentiment"], "negative", f"Failed for: {rev}")
            self.assertGreaterEqual(res["confidence"], 0.40)

    def test_neutral_review_classification(self):
        """Tests that neutral / routine service reviews are classified as neutral."""
        neutral_reviews = [
            "Standard periodic maintenance completed. Job done properly.",
            "Routine brake pad replacement and wheel alignment done on time. Normal charges.",
            "Ordinary service. Oil change and basic checkup performed as expected.",
        ]
        for rev in neutral_reviews:
            res = self.model.predict_sentiment(rev)
            self.assertEqual(res["sentiment"], "neutral", f"Failed for: {rev}")

    def test_missing_and_invalid_review_data(self):
        """Tests that empty, whitespace, or invalid texts are handled safely without crash."""
        empty_res = self.model.predict_sentiment("")
        self.assertEqual(empty_res["sentiment"], "neutral")
        self.assertTrue(empty_res.get("isDefault"))

        whitespace_res = self.model.predict_sentiment("   \n\t  ")
        self.assertEqual(whitespace_res["sentiment"], "neutral")

        punctuation_res = self.model.predict_sentiment("... ??? !!!")
        self.assertEqual(punctuation_res["sentiment"], "neutral")

    def test_garage_sentiment_aggregation(self):
        """Tests calculation of overall sentiment, positive %, neutral %, and negative %."""
        reviews = [
            {"sentiment": "positive", "rating": 5.0},
            {"sentiment": "positive", "rating": 5.0},
            {"sentiment": "positive", "rating": 4.0},
            {"sentiment": "neutral", "rating": 3.0},
            {"sentiment": "negative", "rating": 1.0},
        ]
        rep = calculate_garage_reputation(
            garage_id="test_garage",
            garage_name="Test Bodyshop",
            reviews=reviews,
        )

        self.assertTrue(rep["hasReviewData"])
        self.assertEqual(rep["totalReviews"], 5)
        self.assertEqual(rep["positiveCount"], 3)
        self.assertEqual(rep["neutralCount"], 1)
        self.assertEqual(rep["negativeCount"], 1)
        # Percentages: 3/5 = 60%, 1/5 = 20%, 1/5 = 20%
        self.assertEqual(rep["positivePct"], 60.0)
        self.assertEqual(rep["neutralPct"], 20.0)
        self.assertEqual(rep["negativePct"], 20.0)
        self.assertIn("Positive", rep["overallSentiment"])

    def test_unreviewed_garage_honest_fallback(self):
        """Tests that garages without reviews are marked Unrated without fabricating sentiment."""
        rep = calculate_garage_reputation(
            garage_id="unreviewed_garage",
            garage_name="New Local Workshop",
            reviews=[],
        )

        self.assertFalse(rep["hasReviewData"])
        self.assertEqual(rep["totalReviews"], 0)
        self.assertEqual(rep["positivePct"], 0.0)
        self.assertEqual(rep["neutralPct"], 0.0)
        self.assertEqual(rep["negativePct"], 0.0)
        self.assertEqual(rep["overallSentiment"], "No Data")
        self.assertEqual(rep["sentimentBadge"], "Unrated")

    def test_enrich_garages_with_sentiment(self):
        """Tests that service centres are decorated with sentiment and customerSentiment blocks."""
        sample_garages = [
            {"id": "tata_pune_baner", "name": "Bavaria Motors Tata", "rating": 4.3},
            {"id": "unreviewed_garage_xyz", "name": "Unknown Bodyshop", "rating": None},
        ]
        enriched = self.service.enrich_garages_with_sentiment(sample_garages)

        self.assertEqual(len(enriched), 2)
        reviewed = enriched[0]
        self.assertIn("customerSentiment", reviewed)
        self.assertTrue(reviewed["customerSentiment"]["hasReviewData"])
        self.assertGreater(reviewed["customerSentiment"]["totalReviews"], 0)
        self.assertGreaterEqual(reviewed["customerSentiment"]["positivePct"], 0.0)

        unreviewed = enriched[1]
        self.assertIn("customerSentiment", unreviewed)
        self.assertFalse(unreviewed["customerSentiment"]["hasReviewData"])
        self.assertEqual(unreviewed["customerSentiment"]["totalReviews"], 0)


if __name__ == "__main__":
    unittest.main()
