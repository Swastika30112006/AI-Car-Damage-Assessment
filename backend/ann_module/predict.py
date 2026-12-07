"""
Inference Engine for the Artificial Neural Network (ANN) Module.

Provides:
- Real-time inference for damage severity classification and repair cost regression.
- Extraction of structured features from YOLO detections and vehicle specifications.
- Safe handling of missing or incomplete vehicle data.
- Explicit status tracking: Distinguishes trained ANN inference from fallback baselines.
- Single-instance and multi-instance overall vehicle damage assessment.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import torch
    from backend.ann_module.model import (
        ANNCostRegressor,
        ANNSeverityClassifier,
        IDX_TO_CLASS,
        SEVERITY_CLASSES,
    )
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False
    SEVERITY_CLASSES = ["Minor", "Moderate", "Severe"]
    IDX_TO_CLASS = {i: c for i, c in enumerate(SEVERITY_CLASSES)}

from backend.ann_module.preprocessing import (
    ANNPreprocessor,
    extract_structured_features,
)

logger = logging.getLogger("ann_predict")

SAVED_MODELS_DIR = Path(__file__).resolve().parent / "saved_models"


class ANNDamagePredictor:
    """
    Production Predictor for ANN-based Damage Assessment and Cost Estimation.
    """

    def __init__(self, models_dir: Path = SAVED_MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.cost_model: Optional[Any] = None
        self.severity_model: Optional[Any] = None
        self._np_weights: Optional[Dict[str, np.ndarray]] = None
        self.preprocessor: Optional[ANNPreprocessor] = None
        self.cost_target_scale: float = 10000.0
        self.evaluation_report: Dict[str, Any] = {}
        self.is_trained: bool = False
        self.load_status: str = "uninitialized"

        self._load_saved_artifacts()

    @staticmethod
    def _numpy_mlp_forward(x: np.ndarray, weights: Dict[str, np.ndarray], prefix: str) -> np.ndarray:
        """Executes 4-layer ReLU MLP forward pass (64 -> 32 -> 16 -> out) purely in NumPy."""
        h = x.astype(np.float32)
        for layer_idx in (0, 3, 6):
            w = weights[f"{prefix}network.{layer_idx}.weight"]
            b = weights[f"{prefix}network.{layer_idx}.bias"]
            h = np.maximum(0.0, h @ w.T + b)
        w_out = weights[f"{prefix}network.8.weight"]
        b_out = weights[f"{prefix}network.8.bias"]
        return h @ w_out.T + b_out

    def _load_saved_artifacts(self):
        """Attempts to load trained weights (prefers lightweight NumPy NPZ, falls back to PyTorch .pt)."""
        npz_path = self.models_dir / "ann_weights.npz"
        cost_path = self.models_dir / "ann_cost_model.pt"
        sev_path = self.models_dir / "ann_severity_model.pt"
        prep_path = self.models_dir / "preprocessor_pipeline.json"
        rep_path = self.models_dir / "ann_evaluation_report.json"

        has_npz = npz_path.is_file() and prep_path.is_file()
        has_pt = TORCH_AVAILABLE and cost_path.is_file() and sev_path.is_file() and prep_path.is_file()
        if not (has_npz or has_pt):
            self.is_trained = False
            self.load_status = "not_trained"
            logger.info("ANN model artifacts not found at %s. Status: not_trained.", self.models_dir)
            return

        try:
            # 1. Load Preprocessor
            self.preprocessor = ANNPreprocessor.load(prep_path)
            input_dim = self.preprocessor.feature_dim

            if has_npz:
                with np.load(npz_path) as data:
                    self._np_weights = {k: data[k] for k in data.files}
                self.cost_target_scale = float(self._np_weights["cost_target_scale"][0])
                logger.info("ANN lightweight NumPy weights loaded! Input dimension: %d.", input_dim)
            else:
                # Fallback to PyTorch checkpoints
                cost_ckpt = torch.load(cost_path, map_location="cpu")
                self.cost_target_scale = float(cost_ckpt.get("target_scale", 10000.0))
                self.cost_model = ANNCostRegressor(input_dim=input_dim, dropout_rate=0.0)
                self.cost_model.load_state_dict(cost_ckpt["state_dict"])
                self.cost_model.eval()

                sev_ckpt = torch.load(sev_path, map_location="cpu")
                num_classes = int(sev_ckpt.get("num_classes", len(SEVERITY_CLASSES)))
                self.severity_model = ANNSeverityClassifier(input_dim=input_dim, num_classes=num_classes, dropout_rate=0.0)
                self.severity_model.load_state_dict(sev_ckpt["state_dict"])
                self.severity_model.eval()
                logger.info("ANN PyTorch models successfully loaded! Input dimension: %d.", input_dim)

            # Load Evaluation Report
            if rep_path.is_file():
                with open(rep_path, "r", encoding="utf-8") as f:
                    self.evaluation_report = json.load(f)

            self.is_trained = True
            self.load_status = "trained"

        except Exception as err:
            logger.warning("Failed to load ANN artifacts: %s. Reverting to not_trained status.", err)
            self.is_trained = False
            self.load_status = f"error: {err}"

    def get_status_info(self) -> Dict[str, Any]:
        """Returns metadata regarding training status, architecture, and held-out test metrics."""
        return {
            "status": "trained" if self.is_trained else "not_trained",
            "isTrained": self.is_trained,
            "architecture": {
                "name": "Feedforward Artificial Neural Network (Dense 64 -> 32 -> 16 -> Output)",
                "framework": "PyTorch",
                "optimizer": "Adam (weight_decay=1e-4)",
                "layers": [
                    {"layer": 1, "units": 64, "activation": "ReLU"},
                    {"layer": 2, "units": 32, "activation": "ReLU"},
                    {"layer": 3, "units": 16, "activation": "ReLU"},
                    {"layer": 4, "units": "1 (Cost) / 3 (Severity)", "activation": "Linear / Softmax"},
                ],
                "inputFeatureCount": self.preprocessor.feature_dim if self.preprocessor else None,
            },
            "datasetSource": self.evaluation_report.get(
                "dataset_source",
                "AutoSure Curated Motor Insurance Collision Repair Schedule Dataset",
            ),
            "evaluationMetrics": {
                "regression": self.evaluation_report.get("regression_evaluation", {
                    "mae": None, "rmse": None, "r2": None
                }),
                "classification": self.evaluation_report.get("classification_evaluation", {
                    "accuracy": None, "macro_f1": None
                }),
            },
            "timestamp": self.evaluation_report.get("training_timestamp"),
        }

    def predict_instance(
        self,
        detection: Dict[str, Any],
        vehicle_info: Optional[Any] = None,
        vehicle_year: Optional[int] = None,
        total_detections: int = 1,
    ) -> Dict[str, Any]:
        """
        Executes ANN prediction on a single YOLO damage detection instance.
        """
        features = extract_structured_features(
            detection=detection,
            vehicle_info=vehicle_info,
            vehicle_year=vehicle_year,
            total_detections_count=total_detections,
        )

        if not self.is_trained or self.preprocessor is None or (self._np_weights is None and (self.cost_model is None or self.severity_model is None)):
            # Explicit Untrained Status: Never present fallback as an actual ANN prediction
            return {
                "isTrained": False,
                "modelStatus": "not_trained",
                "message": "ANN model weights not trained. Please train the ANN module to enable neural predictions.",
                "predictedSeverity": None,
                "predictedRepairCost": None,
                "costRange": None,
                "features": features,
            }

        try:
            x_arr = self.preprocessor.transform([features])
            if self._np_weights is not None:
                sev_logits = self._numpy_mlp_forward(x_arr, self._np_weights, "sev__")[0]
                shifted = sev_logits - np.max(sev_logits)
                exp_s = np.exp(shifted)
                sev_probs = exp_s / np.sum(exp_s)
                pred_class_idx = int(np.argmax(sev_probs))
                pred_severity = IDX_TO_CLASS[pred_class_idx]
                sev_conf = float(sev_probs[pred_class_idx])

                cost_scaled = float(self._numpy_mlp_forward(x_arr, self._np_weights, "cost__").reshape(-1)[0])
            else:
                x_tensor = torch.tensor(x_arr)
                with torch.no_grad():
                    sev_logits = self.severity_model(x_tensor)
                    sev_probs = torch.softmax(sev_logits, dim=-1).squeeze(0).numpy()
                    pred_class_idx = int(np.argmax(sev_probs))
                    pred_severity = IDX_TO_CLASS[pred_class_idx]
                    sev_conf = float(sev_probs[pred_class_idx])
                    cost_scaled = self.cost_model(x_tensor).item()

            raw_cost = max(500.0, float(cost_scaled * self.cost_target_scale))
            predicted_cost = int(round(raw_cost / 100.0) * 100)

            # Prediction interval (±15%)
            margin = max(400, int(round(predicted_cost * 0.15 / 100.0) * 100))
            cost_min = max(500, predicted_cost - margin)
            cost_max = predicted_cost + margin

            prob_dict = {
                cname: round(float(sev_probs[i]), 3)
                for i, cname in enumerate(SEVERITY_CLASSES)
            }

            return {
                "isTrained": True,
                "modelStatus": "trained",
                "predictionMethod": "Artificial Neural Network (Feedforward 64-32-16)",
                "predictedSeverity": pred_severity,
                "severityConfidence": round(sev_conf, 3),
                "severityProbabilities": prob_dict,
                "estimatedRepairCost": predicted_cost,
                "estimatedCostRange": [cost_min, cost_max],
                "currency": "INR",
                "featuresExtracted": features,
            }

        except Exception as err:
            logger.exception("Error executing ANN instance prediction: %s", err)
            return {
                "isTrained": False,
                "modelStatus": f"error: {err}",
                "predictedSeverity": None,
                "predictedRepairCost": None,
                "costRange": None,
                "features": features,
            }

    def predict_overall(
        self,
        detections: List[Dict[str, Any]],
        vehicle_info: Optional[Any] = None,
        vehicle_year: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Executes ANN prediction across all detected damage instances for an entire vehicle.
        Aggregates total neural cost and computes maximum damage severity.
        """
        total_detections = len(detections)
        instance_predictions = []
        total_cost_min = 0
        total_cost_max = 0
        total_cost_center = 0

        severity_rank = {"Minor": 1, "Moderate": 2, "Severe": 3}
        highest_sev_rank = 0
        overall_severity = "Minor"

        for det in detections:
            inst_pred = self.predict_instance(
                detection=det,
                vehicle_info=vehicle_info,
                vehicle_year=vehicle_year,
                total_detections=total_detections,
            )
            instance_predictions.append(inst_pred)

            if inst_pred.get("isTrained") and inst_pred.get("estimatedRepairCost"):
                total_cost_center += inst_pred["estimatedRepairCost"]
                cost_range = inst_pred.get("estimatedCostRange", [0, 0])
                total_cost_min += cost_range[0]
                total_cost_max += cost_range[1]

                sev = inst_pred.get("predictedSeverity", "Minor")
                rank = severity_rank.get(sev, 1)
                if rank > highest_sev_rank:
                    highest_sev_rank = rank
                    overall_severity = sev

        # If multiple damage regions exist, apply cluster structural discount on combined labor
        if total_detections > 1 and total_cost_center > 0:
            cluster_discount = 0.90  # 10% overlap labor economy
            total_cost_center = int(round(total_cost_center * cluster_discount / 100.0) * 100)
            total_cost_min = int(round(total_cost_min * cluster_discount / 100.0) * 100)
            total_cost_max = int(round(total_cost_max * cluster_discount / 100.0) * 100)

        status_info = self.get_status_info()

        return {
            "modelStatus": status_info["status"],
            "isTrained": self.is_trained,
            "predictionMethod": "Feedforward Artificial Neural Network (Dense 64-32-16)",
            "overallPredictedSeverity": overall_severity if self.is_trained and detections else None,
            "overallRepairCost": {
                "estimatedCost": total_cost_center if self.is_trained and detections else 0,
                "range": [total_cost_min, total_cost_max] if self.is_trained and detections else [0, 0],
                "currency": "INR",
            },
            "evaluationMetrics": status_info["evaluationMetrics"],
            "architecture": status_info["architecture"],
            "instancePredictions": instance_predictions,
            "totalDamageInstances": total_detections,
        }


# Global singleton instance for application use
_PREDICTOR_INSTANCE: Optional[ANNDamagePredictor] = None


def get_ann_predictor() -> ANNDamagePredictor:
    global _PREDICTOR_INSTANCE
    if _PREDICTOR_INSTANCE is None:
        _PREDICTOR_INSTANCE = ANNDamagePredictor()
    return _PREDICTOR_INSTANCE
