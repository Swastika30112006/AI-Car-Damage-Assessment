"""
ANN (Artificial Neural Network) Module for Vehicle Damage Severity Classification
and Repair Cost Regression.

Provides modular Feedforward Neural Network architectures (Dense 64-32-16),
preprocessors, training pipelines with early stopping, evaluation metrics,
and inference prediction services.
"""

from backend.ann_module.predict import ANNDamagePredictor, get_ann_predictor

__all__ = ["ANNDamagePredictor", "get_ann_predictor"]
