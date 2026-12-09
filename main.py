"""End-to-end run: data -> PyTorch MLP + sklearn baseline -> metrics.json.

Usage:  python main.py [--epochs N] [--out results/metrics.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.data import prepare
from src.evaluate import compute_metrics, train_baseline
from src.model import predict, train_model

RESULTS_DIR = Path(__file__).parent / "results"


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--out", type=str, default="results/metrics.json")
    args = parser.parse_args()

    X_train, X_val, X_test, y_train, y_val, y_test, features, scaler = prepare()
    print(f"features: {len(features)} (30 original + 2 engineered)")
    print(f"split sizes train/val/test: {len(X_train)}/{len(X_val)}/{len(X_test)}")

    model, history = train_model(
        X_train, y_train, X_val, y_val,
        input_dim=X_train.shape[1], epochs=args.epochs,
    )
    print(f"trained {history['epochs_run']} epochs "
          f"(best val loss {history['best_val_loss']:.4f})")

    torch.save(model.state_dict(), RESULTS_DIR / "mlp_model.pt")

    pytorch_metrics = compute_metrics(y_test, predict(model, X_test))
    baseline = train_baseline(X_train, y_train)
    baseline_metrics = compute_metrics(y_test, baseline.predict(X_test))

    results = {
        "dataset": "Breast Cancer Wisconsin (Diagnostic), sklearn load_breast_cancer, 569 rows",
        "features": len(features),
        "split": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "model": "PyTorch MLP 32->64->32->2, ReLU, dropout 0.2, Adam lr=1e-3, "
                 "early stopping (patience 10) on val loss",
        "epochs_run": history["epochs_run"],
        "best_val_loss": round(history["best_val_loss"], 4),
        "pytorch_mlp_test": pytorch_metrics,
        "sklearn_logreg_baseline_test": baseline_metrics,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
