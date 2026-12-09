"""Tests for data loading, cleaning and feature extraction."""

import numpy as np

from src.data import add_features, clean, load_raw, prepare


def test_load_raw_shape_and_no_missing():
    df = load_raw()
    assert df.shape == (569, 31)  # 30 features + target
    assert int(df.isna().sum().sum()) == 0
    assert set(df["target"].unique()) == {0, 1}


def test_clean_removes_duplicates_and_keeps_rows():
    df = load_raw()
    doubled = df.iloc[[0, 0, 1]].copy()
    cleaned = clean(doubled)
    assert len(cleaned) == 2
    assert cleaned.attrs["rows_removed"] == 1


def test_add_features_creates_engineered_columns():
    df = add_features(clean(load_raw()))
    assert "mean_area_per_radius" in df.columns
    assert "mean_concavity_x_smoothness" in df.columns
    assert np.all(np.isfinite(df["mean_area_per_radius"]))


def test_prepare_split_sizes_and_scaling():
    X_train, X_val, X_test, y_train, y_val, y_test, features, _ = prepare()
    assert len(features) == 32
    assert len(X_train) + len(X_val) + len(X_test) == 569
    assert len(X_test) == 114  # 20% of 569
    # Scaled train features: ~zero mean, ~unit variance
    assert abs(X_train.mean()) < 0.1
    assert abs(X_train.std() - 1.0) < 0.15
    # Stratified: both classes present in every split
    for y in (y_train, y_val, y_test):
        assert set(np.unique(y)) == {0, 1}
