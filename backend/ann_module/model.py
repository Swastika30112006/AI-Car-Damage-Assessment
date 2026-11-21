"""
Artificial Neural Network (ANN) Architectures for Vehicle Damage Assessment.

Implements Feedforward Neural Networks for:
1. Repair Cost Regression: Continuous repair cost estimation in INR.
2. Damage Severity Classification: Multi-class categorical severity prediction (Minor, Moderate, Severe).

Architecture:
  Input Layer (D features)
      ↓
  Dense Layer (64 neurons, ReLU activation, Dropout 0.1)
      ↓
  Dense Layer (32 neurons, ReLU activation, Dropout 0.05)
      ↓
  Dense Layer (16 neurons, ReLU activation)
      ↓
  Output Layer (1 unit for regression, C units for classification)
"""

import torch
import torch.nn as nn
from typing import Dict, Any, List


SEVERITY_CLASSES = ["Minor", "Moderate", "Severe"]
CLASS_TO_IDX = {c: i for i, c in enumerate(SEVERITY_CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(SEVERITY_CLASSES)}


class ANNCostRegressor(nn.Module):
    """
    Feedforward ANN for repair cost prediction (Regression).
    Maps preprocessed automotive damage features to repair cost in INR.
    """
    def __init__(self, input_dim: int, dropout_rate: float = 0.10):
        super().__init__()
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)

    def get_architecture_summary(self) -> Dict[str, Any]:
        return {
            "model_type": "Feedforward Artificial Neural Network (ANN Regressor)",
            "input_dimension": self.input_dim,
            "layers": [
                {"layer": 1, "type": "Linear", "units": 64, "activation": "ReLU", "dropout": 0.10},
                {"layer": 2, "type": "Linear", "units": 32, "activation": "ReLU", "dropout": 0.05},
                {"layer": 3, "type": "Linear", "units": 16, "activation": "ReLU", "dropout": 0.0},
                {"layer": 4, "type": "Linear (Output)", "units": 1, "activation": "Linear"}
            ],
            "target": "Estimated Repair Cost (INR)",
            "total_parameters": sum(p.numel() for p in self.parameters())
        }


class ANNSeverityClassifier(nn.Module):
    """
    Feedforward ANN for damage severity prediction (Multi-class Classification).
    Outputs unnormalized class logits for Minor, Moderate, and Severe classes.
    """
    def __init__(self, input_dim: int, num_classes: int = 3, dropout_rate: float = 0.10):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Applies softmax to output class probabilities."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=-1)

    def get_architecture_summary(self) -> Dict[str, Any]:
        return {
            "model_type": "Feedforward Artificial Neural Network (ANN Classifier)",
            "input_dimension": self.input_dim,
            "layers": [
                {"layer": 1, "type": "Linear", "units": 64, "activation": "ReLU", "dropout": 0.10},
                {"layer": 2, "type": "Linear", "units": 32, "activation": "ReLU", "dropout": 0.05},
                {"layer": 3, "type": "Linear", "units": 16, "activation": "ReLU", "dropout": 0.0},
                {"layer": 4, "type": "Linear (Output)", "units": self.num_classes, "activation": "Softmax"}
            ],
            "classes": SEVERITY_CLASSES,
            "total_parameters": sum(p.numel() for p in self.parameters())
        }
