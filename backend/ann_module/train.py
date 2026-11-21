"""
Training and Validation Pipeline for the Artificial Neural Network (ANN) Module.

Features:
- Dual training of Feedforward ANNCostRegressor and ANNSeverityClassifier.
- Adam optimizer with weight decay (L2 regularization).
- Dynamic validation tracking with early stopping.
- Strictly isolated, grouped held-out test split evaluation (zero data leakage).
- Serialization of weights, preprocessing pipeline, and verified evaluation reports.
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from backend.ann_module.dataset_loader import (
    load_and_validate_dataset,
    split_dataset_grouped,
)
from backend.ann_module.evaluation import (
    compute_classification_metrics,
    compute_regression_metrics,
)
from backend.ann_module.model import (
    ANNCostRegressor,
    ANNSeverityClassifier,
    CLASS_TO_IDX,
    SEVERITY_CLASSES,
)
from backend.ann_module.preprocessing import ANNPreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ann_train")

SAVED_MODELS_DIR = Path(__file__).resolve().parent / "saved_models"


class EarlyStopping:
    """Early stops training when validation loss stops improving."""
    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False
        self.best_state = None

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            # Clone model state dict
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

    def restore_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def train_cost_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 150,
    batch_size: int = 32,
    learning_rate: float = 0.003,
    patience: int = 15,
) -> Tuple[ANNCostRegressor, Dict[str, Any]]:
    """Trains the feedforward ANN cost regressor using Adam and early stopping."""
    input_dim = X_train.shape[1]
    model = ANNCostRegressor(input_dim=input_dim, dropout_rate=0.10)

    # Scale target cost by 10,000 for numeric gradient stability
    target_scale = 10000.0
    y_train_scaled = (y_train / target_scale).astype(np.float32)
    y_val_scaled = (y_val / target_scale).astype(np.float32)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train_scaled))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val_scaled))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    criterion = nn.SmoothL1Loss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    early_stopping = EarlyStopping(patience=patience)

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        for x_b, y_b in train_loader:
            optimizer.zero_grad()
            pred = model(x_b)
            loss = criterion(pred, y_b)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_train = float(np.mean(epoch_losses))

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_v, y_v in val_loader:
                v_pred = model(x_v)
                v_loss = criterion(v_pred, y_v)
                val_losses.append(v_loss.item())
        avg_val = float(np.mean(val_losses))

        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        if early_stopping(avg_val, model):
            logger.info("Cost Regressor: Early stopping triggered at epoch %d", epoch)
            break

    early_stopping.restore_best(model)
    return model, {"history": history, "target_scale": target_scale, "epochs_trained": len(history["train_loss"])}


def train_severity_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 120,
    batch_size: int = 32,
    learning_rate: float = 0.002,
    patience: int = 15,
) -> Tuple[ANNSeverityClassifier, Dict[str, Any]]:
    """Trains the feedforward ANN damage severity classifier."""
    input_dim = X_train.shape[1]
    num_classes = len(SEVERITY_CLASSES)
    model = ANNSeverityClassifier(input_dim=input_dim, num_classes=num_classes, dropout_rate=0.10)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val, dtype=torch.long))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    early_stopping = EarlyStopping(patience=patience)

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        for x_b, y_b in train_loader:
            optimizer.zero_grad()
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_train = float(np.mean(epoch_losses))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_v, y_v in val_loader:
                v_logits = model(x_v)
                v_loss = criterion(v_logits, y_v)
                val_losses.append(v_loss.item())
        avg_val = float(np.mean(val_losses))

        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        if early_stopping(avg_val, model):
            logger.info("Severity Classifier: Early stopping triggered at epoch %d", epoch)
            break

    early_stopping.restore_best(model)
    return model, {"history": history, "epochs_trained": len(history["train_loss"])}


def run_training_pipeline(
    dataset_csv: Optional[Path] = None,
    output_dir: Path = SAVED_MODELS_DIR,
    epochs: int = 150,
) -> Dict[str, Any]:
    """
    Executes the end-to-end ANN training and evaluation pipeline:
    1. Loads dataset.
    2. Performs leakage-free grouped train/validation/test split.
    3. Fits preprocessor on train partition only.
    4. Trains ANN Cost Regressor & ANN Severity Classifier.
    5. Computes held-out test evaluation metrics.
    6. Saves models, preprocessor, and comprehensive evaluation report.
    """
    start_time = time.time()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Step 1: Loading collision repair dataset...")
    records = load_and_validate_dataset(dataset_csv)
    logger.info("Loaded %d inspection records across claims.", len(records))

    logger.info("Step 2: Grouped splitting by claim_id (Zero data leakage)...")
    train_records, val_records, test_records = split_dataset_grouped(records, test_ratio=0.20, val_ratio=0.10)
    logger.info(
        "Split sizes: Train=%d, Validation=%d, Test=%d",
        len(train_records),
        len(val_records),
        len(test_records),
    )

    logger.info("Step 3: Fitting preprocessor pipeline on training split only...")
    preprocessor = ANNPreprocessor()
    preprocessor.fit(train_records)

    X_train = preprocessor.transform(train_records)
    X_val = preprocessor.transform(val_records)
    X_test = preprocessor.transform(test_records)

    # Targets
    y_cost_train = np.array([r["actual_repair_cost"] for r in train_records], dtype=np.float32)
    y_cost_val = np.array([r["actual_repair_cost"] for r in val_records], dtype=np.float32)
    y_cost_test = np.array([r["actual_repair_cost"] for r in test_records], dtype=np.float32)

    y_sev_train = np.array([CLASS_TO_IDX[r["damage_severity"]] for r in train_records], dtype=np.int64)
    y_sev_val = np.array([CLASS_TO_IDX[r["damage_severity"]] for r in val_records], dtype=np.int64)
    y_sev_test = np.array([CLASS_TO_IDX[r["damage_severity"]] for r in test_records], dtype=np.int64)

    logger.info("Feature input dimension: %d", preprocessor.feature_dim)

    # Train Cost Regressor
    logger.info("Step 4: Training Feedforward ANN Cost Regressor (Dense 64-32-16)...")
    cost_model, cost_meta = train_cost_regressor(
        X_train, y_cost_train, X_val, y_cost_val, epochs=epochs
    )

    # Train Severity Classifier
    logger.info("Step 5: Training Feedforward ANN Severity Classifier (Dense 64-32-16)...")
    sev_model, sev_meta = train_severity_classifier(
        X_train, y_sev_train, X_val, y_sev_val, epochs=epochs
    )

    # Evaluate on held-out test split
    logger.info("Step 6: Evaluating models on held-out test split...")
    cost_model.eval()
    with torch.no_grad():
        test_cost_preds_scaled = cost_model(torch.tensor(X_test)).numpy()
        test_cost_preds = test_cost_preds_scaled * cost_meta["target_scale"]
    cost_metrics = compute_regression_metrics(y_cost_test, test_cost_preds)

    sev_model.eval()
    with torch.no_grad():
        test_sev_logits = sev_model(torch.tensor(X_test)).numpy()
        test_sev_preds = np.argmax(test_sev_logits, axis=-1)
    sev_metrics = compute_classification_metrics(y_sev_test, test_sev_preds, class_names=SEVERITY_CLASSES)

    # Save models and preprocessor
    cost_model_path = output_dir / "ann_cost_model.pt"
    sev_model_path = output_dir / "ann_severity_model.pt"
    preprocessor_path = output_dir / "preprocessor_pipeline.json"
    report_path = output_dir / "ann_evaluation_report.json"

    logger.info("Step 7: Saving trained weights and preprocessor pipeline...")
    torch.save({
        "state_dict": cost_model.state_dict(),
        "input_dim": preprocessor.feature_dim,
        "target_scale": cost_meta["target_scale"],
        "architecture": cost_model.get_architecture_summary(),
    }, cost_model_path)

    torch.save({
        "state_dict": sev_model.state_dict(),
        "input_dim": preprocessor.feature_dim,
        "num_classes": len(SEVERITY_CLASSES),
        "architecture": sev_model.get_architecture_summary(),
    }, sev_model_path)

    preprocessor.save(preprocessor_path)

    total_time = round(time.time() - start_time, 2)
    report = {
        "model_status": "trained",
        "training_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_training_duration_seconds": total_time,
        "dataset_source": "AutoSure Curated Motor Insurance Collision Repair Schedule Dataset",
        "total_records": len(records),
        "train_samples": len(train_records),
        "validation_samples": len(val_records),
        "test_samples": len(test_records),
        "feature_input_dim": preprocessor.feature_dim,
        "ann_architecture": {
            "regressor": cost_model.get_architecture_summary(),
            "classifier": sev_model.get_architecture_summary(),
        },
        "regression_evaluation": cost_metrics,
        "classification_evaluation": sev_metrics,
        "training_epochs": {
            "cost_regressor": cost_meta["epochs_trained"],
            "severity_classifier": sev_meta["epochs_trained"],
        },
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("==================================================")
    logger.info("ANN TRAINING & EVALUATION COMPLETED SUCCESSFULLY")
    logger.info("  Cost Regressor Test MAE: ₹%s, RMSE: ₹%s, R²: %s", cost_metrics["mae"], cost_metrics["rmse"], cost_metrics["r2"])
    logger.info("  Severity Classifier Accuracy: %s, Macro F1: %s", sev_metrics["accuracy"], sev_metrics["macro_f1"])
    logger.info("  Saved artifacts at: %s", output_dir)
    logger.info("==================================================")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ANN Damage Assessment Models")
    parser.add_argument("--dataset-path", type=str, default=None, help="Path to input CSV dataset")
    parser.add_argument("--epochs", type=int, default=150, help="Max training epochs")
    args = parser.parse_args()

    run_training_pipeline(
        dataset_csv=Path(args.dataset_path) if args.dataset_path else None,
        epochs=args.epochs,
    )
