"""
Machine Learning Sentiment Analysis Classifier for Social Media Analytics.
Implements TF-IDF (Unigram + Bigram) vectorization and multinomial Logistic Regression.

Evaluation & Training:
    - 80/20 Stratified Train/Test Split.
    - Honest metric reporting (Accuracy, Precision, Recall, F1-Score).
    - Confidence probability distribution over {positive, negative, neutral}.
    - Model persistence via pickle/joblib.
"""

import csv
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from backend.sma_module.preprocessing import clean_review_text, preprocess_for_tfidf

DATA_DIR = Path(__file__).resolve().parent / "data"
SAVED_MODELS_DIR = Path(__file__).resolve().parent / "saved_models"
DEFAULT_DATASET_PATH = DATA_DIR / "garage_reviews_dataset.csv"


class SentimentModel:
    """Trains, evaluates, and performs real-time inference on customer reviews."""

    def __init__(self, models_dir: Optional[Path] = None):
        self.models_dir = models_dir or SAVED_MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.vectorizer_path = self.models_dir / "tfidf_vectorizer.pkl"
        self.model_path = self.models_dir / "sentiment_classifier.pkl"
        self.metrics_path = self.models_dir / "evaluation_metrics.json"

        self.vectorizer: Optional[TfidfVectorizer] = None
        self.classifier: Optional[LogisticRegression] = None
        self.evaluation_metrics: Dict[str, Any] = {}
        self.is_trained: bool = False

        self._load_or_train()

    def _load_or_train(self) -> None:
        """Loads saved model artifacts from disk if available, otherwise runs training pipeline."""
        if self.vectorizer_path.is_file() and self.model_path.is_file() and self.metrics_path.is_file():
            try:
                with open(self.vectorizer_path, "rb") as f:
                    self.vectorizer = pickle.load(f)
                with open(self.model_path, "rb") as f:
                    self.classifier = pickle.load(f)
                with open(self.metrics_path, "r", encoding="utf-8") as f:
                    self.evaluation_metrics = json.load(f)
                self.is_trained = True
                return
            except Exception:
                pass

        # If not saved or corrupted, train fresh on default dataset
        if DEFAULT_DATASET_PATH.is_file():
            self.train_and_evaluate(DEFAULT_DATASET_PATH)

    def train_and_evaluate(self, dataset_path: Path) -> Dict[str, Any]:
        """
        Loads CSV dataset, trains TF-IDF + Logistic Regression, evaluates on test set,
        and saves converged model weights.
        """
        texts: List[str] = []
        labels: List[str] = []

        with open(dataset_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                txt = row.get("review_text", "").strip()
                snt = row.get("sentiment", "").strip().lower()
                if txt and snt in {"positive", "negative", "neutral"}:
                    texts.append(preprocess_for_tfidf(txt))
                    labels.append(snt)

        if len(texts) < 15:
            raise ValueError(f"Insufficient training records in {dataset_path}. Found {len(texts)}.")

        # Stratified 80/20 Train/Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            texts,
            labels,
            test_size=0.20,
            random_state=42,
            stratify=labels,
        )

        # 1. Feature Extraction: TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            max_features=2500,
        )
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)

        # 2. Sentiment Classifier: Logistic Regression
        self.classifier = LogisticRegression(
            C=1.5,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        self.classifier.fit(X_train_vec, y_train)

        # 3. Model Evaluation on held-out test split
        y_pred = self.classifier.predict(X_test_vec)
        acc = float(accuracy_score(y_test, y_pred))

        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )
        weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="weighted", zero_division=0
        )

        # Per-class breakdown
        classes = sorted(list(set(labels)))
        p_class, r_class, f_class, s_class = precision_recall_fscore_support(
            y_test, y_pred, labels=classes, zero_division=0
        )
        per_class_metrics = {}
        for idx, cls_name in enumerate(classes):
            per_class_metrics[cls_name] = {
                "precision": round(float(p_class[idx]), 4),
                "recall": round(float(r_class[idx]), 4),
                "f1Score": round(float(f_class[idx]), 4),
                "testSupport": int(s_class[idx]),
            }

        cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

        self.evaluation_metrics = {
            "modelName": "TF-IDF + Logistic Regression (Multinomial)",
            "datasetSize": len(texts),
            "trainSamples": len(X_train),
            "testSamples": len(X_test),
            "accuracy": round(acc, 4),
            "macroPrecision": round(float(macro_p), 4),
            "macroRecall": round(float(macro_r), 4),
            "macroF1Score": round(float(macro_f1), 4),
            "weightedF1Score": round(float(weighted_f1), 4),
            "classes": classes,
            "perClassMetrics": per_class_metrics,
            "confusionMatrix": cm,
            "hyperparameters": {
                "vectorizer": "TF-IDF (1-2 ngrams, sublinear_tf=True)",
                "classifier": "LogisticRegression(C=1.5, class_weight='balanced')",
                "testSplit": 0.20,
            },
        }

        # Save artifacts
        with open(self.vectorizer_path, "wb") as f:
            pickle.dump(self.vectorizer, f)
        with open(self.model_path, "wb") as f:
            pickle.dump(self.classifier, f)
        with open(self.metrics_path, "w", encoding="utf-8") as f:
            json.dump(self.evaluation_metrics, f, indent=2)

        self.is_trained = True
        return self.evaluation_metrics

    def predict_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Classifies review text into positive, negative, or neutral with confidence probabilities.
        """
        if not self.is_trained or self.vectorizer is None or self.classifier is None:
            raise RuntimeError("Sentiment analysis model is not initialized or trained.")

        if not text or not text.strip():
            return {
                "sentiment": "neutral",
                "confidence": 0.333,
                "probabilities": {"positive": 0.333, "negative": 0.333, "neutral": 0.334},
                "cleanedText": "",
                "isDefault": True,
            }

        clean = preprocess_for_tfidf(text)
        if not clean:
            return {
                "sentiment": "neutral",
                "confidence": 0.333,
                "probabilities": {"positive": 0.333, "negative": 0.333, "neutral": 0.334},
                "cleanedText": "",
                "isDefault": True,
            }

        vec = self.vectorizer.transform([clean])
        predicted_class = self.classifier.predict(vec)[0]
        probs = self.classifier.predict_proba(vec)[0]

        prob_dict = {}
        for idx, cls_name in enumerate(self.classifier.classes_):
            prob_dict[cls_name] = round(float(probs[idx]), 4)

        confidence = round(float(max(probs)), 4)

        return {
            "sentiment": predicted_class,
            "confidence": confidence,
            "probabilities": prob_dict,
            "cleanedText": clean,
            "isDefault": False,
        }

    def get_evaluation_metrics(self) -> Dict[str, Any]:
        """Returns the honest evaluation metrics of the model on the held-out test split."""
        return dict(self.evaluation_metrics)


_global_sentiment_model: Optional[SentimentModel] = None


def get_sentiment_model() -> SentimentModel:
    """Returns singleton instance of SentimentModel."""
    global _global_sentiment_model
    if _global_sentiment_model is None:
        _global_sentiment_model = SentimentModel()
    return _global_sentiment_model
