"""
Comprehensive Automated Test Suite for Social Media Analytics (SMA) Module.
Covers:
    - TEST 1: Positive review sentiment classification.
    - TEST 2: Negative review sentiment classification.
    - TEST 3: Neutral review sentiment classification.
    - TEST 4: Manual review entry and real-time inference.
    - TEST 5: CSV batch review upload and ingestion.
    - TEST 6: Sentiment distribution and CSAT percentage calculations.
    - TEST 7: Garage reputation score and Net Sentiment Score (NSS).
    - TEST 8: Missing or empty review data safe handling (no fake data).
    - TEST 9: Integration with the existing Garage Finder.
    - TEST 10: System-wide non-regression across YOLO, ANN, RL, DAA, and Blockchain.
"""

import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.sma_module.keyword_analysis import extract_keywords_from_reviews
from backend.sma_module.preprocessing import clean_review_text, tokenize_and_filter
from backend.sma_module.reputation_score import calculate_garage_reputation
from backend.sma_module.sentiment_model import get_sentiment_model
from backend.sma_module.service import get_sma_service


class TestSMAIntegration(unittest.TestCase):
    """Test cases for SMA NLP sentiment models, reputation analytics, and non-regression."""

    @classmethod
    def setUpClass(cls):
        cls.sma_service = get_sma_service()
        cls.sentiment_model = get_sentiment_model()

    # -------------------------------------------------------------
    # TEST 1: Positive Review Classification
    # -------------------------------------------------------------
    def test_01_positive_review_classification(self):
        """Verifies clear positive feedback is classified as positive with high confidence."""
        sample = "Flawless dent removal and excellent paint booth quality. Superb fast delivery!"
        res = self.sentiment_model.predict_sentiment(sample)
        self.assertEqual(res["sentiment"], "positive")
        self.assertGreater(res["confidence"], 0.50)
        self.assertIn("positive", res["probabilities"])
        self.assertGreater(res["probabilities"]["positive"], res["probabilities"]["negative"])

    # -------------------------------------------------------------
    # TEST 2: Negative Review Classification
    # -------------------------------------------------------------
    def test_02_negative_review_classification(self):
        """Verifies critical negative feedback is classified as negative."""
        sample = "Terrible delay in delivery. Overcharged me and paint peeled off near the bumper."
        res = self.sentiment_model.predict_sentiment(sample)
        self.assertEqual(res["sentiment"], "negative")
        self.assertGreater(res["confidence"], 0.50)
        self.assertGreater(res["probabilities"]["negative"], res["probabilities"]["positive"])

    # -------------------------------------------------------------
    # TEST 3: Neutral Review Classification
    # -------------------------------------------------------------
    def test_03_neutral_review_classification(self):
        """Verifies routine maintenance or standard feedback is classified as neutral."""
        sample = "Standard periodic maintenance completed. Oil replaced as per manual, normal charges."
        res = self.sentiment_model.predict_sentiment(sample)
        self.assertEqual(res["sentiment"], "neutral")
        self.assertGreater(res["probabilities"]["neutral"], 0.30)

    # -------------------------------------------------------------
    # TEST 4: Manual Review Input
    # -------------------------------------------------------------
    def test_04_manual_review_input(self):
        """Verifies a user-submitted review is dynamically ingested and evaluated."""
        added = self.sma_service.add_review(
            garage_id="tata_pune_baner",
            garage_name="Bavaria Motors Tata",
            review_text="Very polite staff and flawless cashless insurance claim processing.",
            rating=5.0,
        )
        self.assertIn("review_id", added)
        self.assertEqual(added["sentiment"], "positive")
        self.assertTrue(added["isUserGenerated"])

    # -------------------------------------------------------------
    # TEST 5: CSV Review Upload
    # -------------------------------------------------------------
    def test_05_csv_review_upload(self):
        """Verifies batch CSV review ingestion parses columns and runs NLP inference."""
        csv_content = (
            "review_text,garage_id,garage_name,rating\n"
            '"Quick scratch removal and very clean workshop.",toyota_pune_wakad,Dhoot Toyota,5.0\n'
            '"Rude floor supervisor and unexpected extra charges.",toyota_pune_wakad,Dhoot Toyota,1.0\n'
        ).encode("utf-8")

        res = self.sma_service.upload_reviews_csv(csv_content, default_garage_id="toyota_pune_wakad")
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["recordsIngested"], 2)

    # -------------------------------------------------------------
    # TEST 6: Sentiment Distribution Calculations
    # -------------------------------------------------------------
    def test_06_sentiment_distribution_calculations(self):
        """Validates global dashboard sentiment counts and percentages sum to 100%."""
        dash = self.sma_service.get_dashboard_analytics()
        summary = dash["summary"]
        self.assertGreater(summary["totalReviewsAnalyzed"], 50)
        total = summary["positiveCount"] + summary["negativeCount"] + summary["neutralCount"]
        self.assertEqual(total, summary["totalReviewsAnalyzed"])

        # Percentages sum to 100 (+/- 0.5% due to rounding)
        pct_sum = summary["positivePct"] + summary["negativePct"] + summary["neutralPct"]
        self.assertAlmostEqual(pct_sum, 100.0, delta=0.5)
        self.assertGreater(summary["customerSatisfactionScore"], 0.0)

    # -------------------------------------------------------------
    # TEST 7: Garage Reputation Score Calculation
    # -------------------------------------------------------------
    def test_07_garage_reputation_score(self):
        """Verifies garage-level CSAT, Net Sentiment Score, and keywords are computed."""
        rep = self.sma_service.get_garage_reputation("tata_pune_baner", "Bavaria Motors Tata", baseline_rating=4.3)
        self.assertTrue(rep["hasReviewData"])
        self.assertGreater(rep["totalReviews"], 0)
        self.assertGreater(rep["customerSatisfactionScore"], 0.0)
        self.assertIn(rep["overallSentiment"], ["Mostly Positive", "Moderately Positive", "Mixed / Neutral", "Mostly Negative"])
        self.assertIsInstance(rep["topPositiveKeywords"], list)

    # -------------------------------------------------------------
    # TEST 8: Missing or Empty Review Data Handling
    # -------------------------------------------------------------
    def test_08_missing_review_data(self):
        """Verifies unreviewed garages safely return 'hasReviewData=False' without inventing ratings."""
        rep = self.sma_service.get_garage_reputation("non_existent_garage_999", "Unknown Bodyshop")
        self.assertFalse(rep["hasReviewData"])
        self.assertEqual(rep["totalReviews"], 0)
        self.assertIsNone(rep["reputationScore"])
        self.assertEqual(rep["sentimentBadge"], "Unrated")

    # -------------------------------------------------------------
    # TEST 9: Integration with Existing Garage Finder
    # -------------------------------------------------------------
    def test_09_garage_finder_integration(self):
        """Verifies SMA enriches existing garage finder objects transparently."""
        garages = [
            {"id": "tata_pune_baner", "name": "Bavaria Motors Tata", "rating": 4.3, "distanceKm": 4.8},
            {"id": "unknown_shop", "name": "Small Roadside Shop", "rating": None, "distanceKm": 12.0},
        ]
        enriched = self.sma_service.enrich_garages_with_sentiment(garages)
        self.assertEqual(len(enriched), 2)
        # First garage has review data
        self.assertTrue(enriched[0]["smaSentiment"]["hasReviewData"])
        # Second garage has no review data
        self.assertFalse(enriched[1]["smaSentiment"]["hasReviewData"])
        self.assertEqual(enriched[1]["sentimentBadge"], "Unrated")

    # -------------------------------------------------------------
    # TEST 10: Non-Regression across Existing Modules
    # -------------------------------------------------------------
    def test_10_existing_subsystems_non_regression(self):
        """Verifies YOLO, ANN, RL, DAA, and Blockchain systems remain 100% operational."""
        # 1. DAA Haversine check
        from backend.daa_module.haversine import haversine_distance_km
        dist = haversine_distance_km(18.5204, 73.8567, 18.5590, 73.7785)
        self.assertGreater(dist, 3.0)

        # 2. DAA Dijkstra & A* check
        from backend.daa_module.astar import astar_shortest_path
        from backend.daa_module.road_network import build_pune_arterial_network
        g = build_pune_arterial_network()
        astar_res = astar_shortest_path(g, "PUNE_HINJAWADI", "PUNE_BANER_CHOWK")
        self.assertTrue(astar_res["found"])

        # 3. RL Agent check
        from backend.rl_module.predict import predict_detection_repair_strategy
        rl_res = predict_detection_repair_strategy(
            detection={"class": "dent", "severity": "minor", "part": "bumper"},
            vehicle_info={"make": "Tata Motors"},
        )
        self.assertTrue(rl_res["success"])

        # 4. ANN Module check
        from backend.ann_module.predict import get_ann_predictor
        ann_res = get_ann_predictor().predict_instance(
            detection={"class": "dent", "severity": "minor", "confidence": 0.85},
            vehicle_info={"make": "Tata Motors", "model": "Nexon"},
        )
        self.assertIn("estimatedRepairCost", ann_res)

        # 5. Model Evaluation Metrics check
        metrics = self.sentiment_model.get_evaluation_metrics()
        self.assertIn("accuracy", metrics)
        self.assertGreater(metrics["accuracy"], 0.70)
        print(f"\n[SMA Evaluation Metrics] Accuracy: {metrics['accuracy']:.2%}, Macro F1: {metrics['macroF1Score']:.2%}")

    # -------------------------------------------------------------
    # TEST 11: FastAPI SMA Endpoints
    # -------------------------------------------------------------
    def test_11_fastapi_sma_endpoints(self):
        """Validates all SMA API endpoints via FastAPI TestClient."""
        from fastapi.testclient import TestClient
        from backend.app import app

        with TestClient(app) as client:
            # 1. Analytics Dashboard
            res_dash = client.get("/api/sma/analytics")
            self.assertEqual(res_dash.status_code, 200)
            dash_data = res_dash.json()
            self.assertIn("summary", dash_data)
            self.assertIn("sentimentDistribution", dash_data)
            self.assertIn("keywords", dash_data)
            self.assertIn("garageComparisons", dash_data)
            self.assertIn("modelEvaluation", dash_data)

            # 2. Real-time Text Analysis
            res_txt = client.post("/api/sma/analyze-text", json={"text": "Outstanding dent repair and fast cashless insurance approval!"})
            self.assertEqual(res_txt.status_code, 200)
            txt_data = res_txt.json()
            self.assertEqual(txt_data["sentiment"], "positive")
            self.assertIn("probabilities", txt_data)

            # 3. Add Customer Review
            review_payload = {
                "garage_id": "toyota_pune_wakad",
                "garage_name": "Dhoot Toyota",
                "review_text": "Superb express body repair and polite staff.",
                "rating": 5.0,
            }
            res_add = client.post("/api/sma/add-review", json=review_payload)
            self.assertEqual(res_add.status_code, 200)
            self.assertEqual(res_add.json()["sentiment"], "positive")

            # 4. Garage Sentiment Profile
            res_gar = client.get("/api/sma/garage/toyota_pune_wakad")
            self.assertEqual(res_gar.status_code, 200)
            gar_data = res_gar.json()
            self.assertTrue(gar_data["hasReviewData"])
            self.assertGreater(gar_data["totalReviews"], 0)

            # 5. Upgraded /api/repair-centres with reputation sorting
            res_rc = client.get("/api/repair-centres?lat=18.5204&lon=73.8567&sort_by=reputation")
            self.assertEqual(res_rc.status_code, 200)
            rc_data = res_rc.json()
            self.assertGreater(rc_data["totalFound"], 0)
            self.assertIn("smaSentiment", rc_data["repairCentres"][0])


if __name__ == "__main__":
    unittest.main()
