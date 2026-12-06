"""
Review Dataset Manager and Dynamic Ingestion Pipeline.
Handles base CSV review data, dynamic manual inputs, and uploaded CSV batches.
"""

import csv
import io
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.sma_module.sentiment_model import DEFAULT_DATASET_PATH, get_sentiment_model


class ReviewDatasetManager:
    """Maintains active customer feedback repository with dynamic ingestion support."""

    def __init__(self, base_csv_path: Optional[Path] = None):
        self.base_csv_path = base_csv_path or DEFAULT_DATASET_PATH
        self.reviews: List[Dict[str, Any]] = []
        self._load_base_reviews()

    def _load_base_reviews(self) -> None:
        """Reads initial reviews from the base CSV file."""
        if not self.base_csv_path.is_file():
            return

        with open(self.base_csv_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rev_text = row.get("review_text", "").strip()
                if not rev_text:
                    continue
                self.reviews.append({
                    "review_id": row.get("review_id") or f"REV_{len(self.reviews)+1:03d}",
                    "garage_id": row.get("garage_id", "generic_local").strip(),
                    "garage_name": row.get("garage_name", "Automotive Workshop").strip(),
                    "review_text": rev_text,
                    "sentiment": row.get("sentiment", "neutral").strip().lower(),
                    "rating": float(row.get("rating", 4.0)) if row.get("rating") else 4.0,
                    "source": row.get("source", "Public Review"),
                    "created_at": row.get("created_at") or datetime.now().strftime("%Y-%m-%d"),
                    "isUserGenerated": False,
                })

    def get_all_reviews(self) -> List[Dict[str, Any]]:
        """Returns all loaded reviews."""
        return list(self.reviews)

    def get_reviews_by_garage(self, garage_id: Any) -> List[Dict[str, Any]]:
        """Finds all reviews belonging to a specific garage identifier."""
        gid = str(garage_id).lower().strip()
        return [r for r in self.reviews if str(r.get("garage_id", "")).lower() == gid]

    def add_review(
        self,
        garage_id: str,
        garage_name: str,
        review_text: str,
        rating: Optional[float] = None,
        source: str = "User Submitted Review",
    ) -> Dict[str, Any]:
        """
        Ingests a single customer review, executes real-time NLP sentiment prediction,
        and attaches it to the live repository.
        """
        model = get_sentiment_model()
        pred = model.predict_sentiment(review_text)

        rev_id = f"USR_{uuid.uuid4().hex[:8].upper()}"
        new_record = {
            "review_id": rev_id,
            "garage_id": garage_id.strip(),
            "garage_name": garage_name.strip(),
            "review_text": review_text.strip(),
            "sentiment": pred["sentiment"],
            "confidence": pred["confidence"],
            "probabilities": pred["probabilities"],
            "rating": float(rating) if rating is not None else (5.0 if pred["sentiment"] == "positive" else 1.0 if pred["sentiment"] == "negative" else 3.0),
            "source": source,
            "created_at": datetime.now().strftime("%Y-%m-%d"),
            "isUserGenerated": True,
        }

        self.reviews.append(new_record)
        return new_record

    def ingest_csv_bytes(self, file_bytes: bytes, default_garage_id: str = "custom_upload") -> Dict[str, Any]:
        """
        Parses and ingests a custom CSV review file uploaded by the user/surveyor.
        Expected columns: review_text, optional: garage_id, garage_name, rating, sentiment.
        """
        stream = io.StringIO(file_bytes.decode("utf-8", errors="ignore"))
        reader = csv.DictReader(stream)

        added_count = 0
        model = get_sentiment_model()

        for row in reader:
            txt = row.get("review_text") or row.get("text") or row.get("review") or ""
            txt = txt.strip()
            if not txt:
                continue

            gid = row.get("garage_id") or default_garage_id
            gname = row.get("garage_name") or "Uploaded Workshop"

            # Check if sentiment was supplied or needs NLP prediction
            snt = (row.get("sentiment") or "").strip().lower()
            if snt not in {"positive", "negative", "neutral"}:
                pred = model.predict_sentiment(txt)
                snt = pred["sentiment"]

            rating_raw = row.get("rating")
            rating_val = float(rating_raw) if rating_raw else 4.0

            rec = {
                "review_id": row.get("review_id") or f"UPL_{len(self.reviews)+1:03d}",
                "garage_id": gid.strip(),
                "garage_name": gname.strip(),
                "review_text": txt,
                "sentiment": snt,
                "rating": rating_val,
                "source": "Uploaded CSV",
                "created_at": row.get("created_at") or datetime.now().strftime("%Y-%m-%d"),
                "isUserGenerated": True,
            }
            self.reviews.append(rec)
            added_count += 1

        return {
            "status": "success",
            "recordsIngested": added_count,
            "totalRepositoryReviews": len(self.reviews),
        }


_global_review_manager: Optional[ReviewDatasetManager] = None


def get_review_manager() -> ReviewDatasetManager:
    """Returns singleton ReviewDatasetManager."""
    global _global_review_manager
    if _global_review_manager is None:
        _global_review_manager = ReviewDatasetManager()
    return _global_review_manager
