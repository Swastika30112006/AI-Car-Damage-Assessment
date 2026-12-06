"""
Data Preprocessing Pipeline for the Artificial Neural Network (ANN) Module.

Provides robust, self-contained feature engineering, numerical scaling,
categorical one-hot encoding, and missing-value imputation.
Completely serializable to JSON to guarantee identical transformations
between training and live inference without external C-extension dependencies.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


CATEGORICAL_FEATURES = [
    "make",
    "category",
    "damage_type",
    "component_category",
    "material_type",
]

NUMERICAL_FEATURES = [
    "segment_cost_tier",
    "hourly_labor_rate",
    "part_baseline_price",
    "normalized_damage_area",
    "damage_area_pct",
    "total_damage_count",
    "vehicle_age_years",
    "detection_confidence",
    "is_structural",
]

NUMERICAL_DEFAULTS = {
    "segment_cost_tier": 1.25,
    "hourly_labor_rate": 650.0,
    "part_baseline_price": 6000.0,
    "normalized_damage_area": 4500.0,
    "damage_area_pct": 2.5,
    "total_damage_count": 1.0,
    "vehicle_age_years": 3.0,
    "detection_confidence": 0.80,
    "is_structural": 0.0,
}

CATEGORICAL_DEFAULTS = {
    "make": "Standard Make",
    "category": "Compact SUV",
    "damage_type": "dent",
    "component_category": "bumper",
    "material_type": "sheet_metal",
}


class ANNPreprocessor:
    """
    Standardizing Preprocessor for tabular vehicle damage features.
    Handles categorical one-hot encoding, missing value imputation,
    and z-score numerical standardization.
    """

    def __init__(self):
        self.categorical_vocab: Dict[str, List[str]] = {}
        self.numerical_means: Dict[str, float] = {}
        self.numerical_stds: Dict[str, float] = {}
        self.feature_names_: List[str] = []
        self.is_fitted: bool = False

    def fit(self, records: List[Dict[str, Any]]) -> "ANNPreprocessor":
        """Fits vocabulary and statistics on training records."""
        if not records:
            raise ValueError("Cannot fit preprocessor on empty dataset.")

        # 1. Build categorical vocabularies
        self.categorical_vocab = {}
        for cat_feat in CATEGORICAL_FEATURES:
            vals = set()
            for r in records:
                val = str(r.get(cat_feat, CATEGORICAL_DEFAULTS.get(cat_feat, "unknown"))).lower().strip()
                if val:
                    vals.add(val)
            sorted_vals = sorted(list(vals))
            self.categorical_vocab[cat_feat] = sorted_vals

        # 2. Compute numerical means and standard deviations
        self.numerical_means = {}
        self.numerical_stds = {}
        for num_feat in NUMERICAL_FEATURES:
            values = []
            default_val = NUMERICAL_DEFAULTS.get(num_feat, 0.0)
            for r in records:
                v = r.get(num_feat)
                try:
                    val_float = float(v) if v is not None and not np.isnan(float(v)) else default_val
                except (ValueError, TypeError):
                    val_float = default_val
                values.append(val_float)

            arr = np.array(values, dtype=np.float32)
            mean_val = float(np.mean(arr))
            std_val = float(np.std(arr))
            if std_val < 1e-6:
                std_val = 1.0  # Prevent zero-division

            self.numerical_means[num_feat] = mean_val
            self.numerical_stds[num_feat] = std_val

        # 3. Construct feature names list
        self.feature_names_ = []
        for cat_feat in CATEGORICAL_FEATURES:
            for cat_val in self.categorical_vocab[cat_feat]:
                self.feature_names_.append(f"{cat_feat}_{cat_val}")
            self.feature_names_.append(f"{cat_feat}_other")

        for num_feat in NUMERICAL_FEATURES:
            self.feature_names_.append(num_feat)

        self.is_fitted = True
        return self

    def transform(self, records: List[Dict[str, Any]]) -> np.ndarray:
        """Transforms raw records into standardized feature matrix (N, D)."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transforming data.")

        matrix = []
        for r in records:
            row_feats: List[float] = []

            # 1. Categorical one-hot encoding with 'other' fallback
            for cat_feat in CATEGORICAL_FEATURES:
                raw_val = str(r.get(cat_feat, CATEGORICAL_DEFAULTS.get(cat_feat, "unknown"))).lower().strip()
                vocab = self.categorical_vocab.get(cat_feat, [])
                encoded = [0.0] * (len(vocab) + 1)
                if raw_val in vocab:
                    idx = vocab.index(raw_val)
                    encoded[idx] = 1.0
                else:
                    # Map unseen category to 'other' slot
                    encoded[-1] = 1.0
                row_feats.extend(encoded)

            # 2. Numerical standardization (z-score scaling) with imputation
            for num_feat in NUMERICAL_FEATURES:
                default_val = NUMERICAL_DEFAULTS.get(num_feat, 0.0)
                v = r.get(num_feat)
                try:
                    val_float = float(v) if v is not None and not np.isnan(float(v)) else default_val
                except (ValueError, TypeError):
                    val_float = default_val

                mean = self.numerical_means.get(num_feat, 0.0)
                std = self.numerical_stds.get(num_feat, 1.0)
                scaled_val = (val_float - mean) / std
                row_feats.append(float(scaled_val))

            matrix.append(row_feats)

        return np.array(matrix, dtype=np.float32)

    def fit_transform(self, records: List[Dict[str, Any]]) -> np.ndarray:
        return self.fit(records).transform(records)

    @property
    def feature_dim(self) -> int:
        return len(self.feature_names_)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "categorical_vocab": self.categorical_vocab,
            "numerical_means": self.numerical_means,
            "numerical_stds": self.numerical_stds,
            "feature_names": self.feature_names_,
            "feature_dim": self.feature_dim,
            "is_fitted": self.is_fitted,
        }

    def save(self, filepath: Union[str, Path]):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "ANNPreprocessor":
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Preprocessor config not found at {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        preprocessor = cls()
        preprocessor.categorical_vocab = data.get("categorical_vocab", {})
        preprocessor.numerical_means = data.get("numerical_means", {})
        preprocessor.numerical_stds = data.get("numerical_stds", {})
        preprocessor.feature_names_ = data.get("feature_names", [])
        preprocessor.is_fitted = data.get("is_fitted", False)
        return preprocessor


def extract_structured_features(
    detection: Dict[str, Any],
    vehicle_info: Optional[Any] = None,
    vehicle_year: Optional[int] = None,
    total_detections_count: int = 1,
) -> Dict[str, Any]:
    """
    Extracts structured features from a single YOLO detection instance,
    vehicle specifications catalog, and component mapper results.
    Safely handles missing or unconfirmed inputs.
    """
    # 1. Vehicle attributes
    make = (getattr(vehicle_info, "make", None) or "Standard Make").lower().strip()
    category = (getattr(vehicle_info, "category", None) or "Compact SUV").lower().strip()
    tier = float(getattr(vehicle_info, "segment_cost_tier", 1.25))
    labor_rate = float(getattr(vehicle_info, "hourly_labor_rate", 650.0))

    # Age calculation
    current_year = 2026
    year = vehicle_year if vehicle_year and 1990 <= vehicle_year <= 2026 else 2023
    age_years = max(0.0, float(current_year - year))

    # 2. Damage attributes
    raw_class = str(detection.get("class", "dent")).lower().strip()
    # Normalize damage type
    if "dent" in raw_class:
        damage_type = "dent"
    elif "scratch" in raw_class or "scuff" in raw_class:
        damage_type = "scratch"
    elif "crack" in raw_class:
        damage_type = "crack"
    elif "paint" in raw_class or "peel" in raw_class or "chip" in raw_class:
        damage_type = "paint_peeling"
    elif "glass" in raw_class:
        damage_type = "glass_shatter"
    elif "lamp" in raw_class:
        damage_type = "lamp_broken"
    elif "tire" in raw_class or "tyre" in raw_class:
        damage_type = "flat_tire"
    else:
        damage_type = raw_class

    confidence = float(detection.get("confidence", 0.75))
    area_px = float(
        detection.get(
            "normalizedDamageAreaPixels",
            detection.get("normalizedArea", detection.get("area_pixels", 4500.0)),
        )
    )
    # Prefer actual pixel mask percentage of the original image when supplied
    if detection.get("maskAreaPercent") is not None:
        area_pct = round(min(100.0, max(0.01, float(detection["maskAreaPercent"]))), 4)
    else:
        area_pct = round(min(100.0, max(0.01, (area_px / 409600.0) * 100.0)), 3)

    # 3. Component attributes
    comp_id = str(detection.get("componentId", "general_panel")).lower().strip()
    comp_cat = str(detection.get("componentCategory", "panel")).lower().strip()
    if "bumper" in comp_id:
        comp_category = "bumper"
        mat_type = "plastic"
    elif "windshield" in comp_id or "glass" in comp_id:
        comp_category = "glass"
        mat_type = "glass"
    elif "headlight" in comp_id or "tail_light" in comp_id or "lamp" in comp_id:
        comp_category = "lighting"
        mat_type = "plastic"
    elif "wheel" in comp_id:
        comp_category = "wheel"
        mat_type = "composite"
    else:
        comp_category = comp_cat or "panel"
        mat_type = "sheet_metal"

    # Part baseline price lookup
    part_price = 5500.0
    if vehicle_info and hasattr(vehicle_info, "part_prices") and isinstance(vehicle_info.part_prices, dict):
        if comp_id in vehicle_info.part_prices:
            part_price = float(vehicle_info.part_prices[comp_id])
        else:
            part_price = float(5000.0 * tier)
    else:
        part_price = float(5000.0 * tier)

    is_structural = 1.0 if comp_category in ["chassis", "pillar", "roof"] else 0.0

    return {
        "make": make,
        "category": category,
        "damage_type": damage_type,
        "component_category": comp_category,
        "material_type": mat_type,
        "segment_cost_tier": tier,
        "hourly_labor_rate": labor_rate,
        "part_baseline_price": part_price,
        "normalized_damage_area": area_px,
        "damage_area_pct": area_pct,
        "total_damage_count": float(max(1, total_detections_count)),
        "vehicle_age_years": age_years,
        "detection_confidence": confidence,
        "is_structural": is_structural,
    }
