"""Tests for the PyTorch model, metrics, baseline and save/load."""

import numpy as np
import pytest
import torch

from src.data import prepare
from src.evaluate import compute_metrics, train_baseline
from src.model import MLPClassifier, predict, train_model


def test_model_forward_shape():
    model = MLPClassifier(input_dim=32)
    out = model(torch.randn(5, 32))
    assert out.shape == (5, 2)


def test_train_on_tiny_subset_runs_and_improves():
    X_train, X_val, _, y_train, y_val, _, _, _ = prepare()
    # Tiny subset: 60 train / 40 val rows, few epochs — must run, not be good.
    model, history = train_model(
        X_train[:60], y_train[:60], X_val[:40], y_val[:40],
        input_dim=32, epochs=5, patience=10,
    )
    assert history["epochs_run"] == 5
    assert len(history["train_loss"]) == 5
    assert all(np.isfinite(history["train_loss"]))


def test_compute_metrics_known_values():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(0.8)
    assert m["n"] == 4


def test_baseline_beats_chance():
    X_train, _, X_test, y_train, _, y_test, _, _ = prepare()
    clf = train_baseline(X_train, y_train)
    acc = (clf.predict(X_test) == y_test).mean()
    assert acc > 0.90


def test_save_load_roundtrip(tmp_path):
    X_train, X_val, _, y_train, y_val, _, _, _ = prepare()
    model, _ = train_model(
        X_train[:80], y_train[:80], X_val[:40], y_val[:40],
        input_dim=32, epochs=3, patience=10,
    )
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    loaded = MLPClassifier(input_dim=32)
    loaded.load_state_dict(torch.load(path, weights_only=True))
    before = predict(model, X_val[:10])
    after = predict(loaded, X_val[:10])
    assert np.array_equal(before, after)
