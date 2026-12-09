"""Data loading, cleaning and feature extraction.

Dataset: Breast Cancer Wisconsin (Diagnostic) — a real, labelled dataset
shipped with scikit-learn (``sklearn.datasets.load_breast_cancer``), 569
samples, 30 numeric features computed from digitised fine-needle-aspirate
images of breast masses, target 0 = malignant, 1 = benign.
Source: W. H. Wolberg et al., University of Wisconsin Hospitals, Madison.
No invented or synthetic rows are used; the only added columns are the
deterministic engineered features in :func:`add_features`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_raw() -> pd.DataFrame:
    """Load the dataset into a DataFrame with a ``target`` column."""
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    df = df.rename(columns={"target": "target"})
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows and any rows with missing values.

    The source dataset has no missing values; the checks are kept so the
    pipeline is honest about what it verified rather than assuming it.
    Returns the cleaned frame and records what was removed in ``df.attrs``.
    """
    n_before = len(df)
    n_missing_before = int(df.isna().sum().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.dropna().reset_index(drop=True)
    df.attrs["rows_removed"] = n_before - len(df)
    df.attrs["missing_values_found"] = n_missing_before
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add two deterministic engineered features.

    * ``mean_area_per_radius`` — mean area divided by mean radius
      (a scale-free shape ratio).
    * ``mean_concavity_x_smoothness`` — interaction of mean concavity
      and mean smoothness, two shape descriptors that individually
      separate the classes.
    """
    df = df.copy()
    df["mean_area_per_radius"] = df["mean area"] / df["mean radius"]
    df["mean_concavity_x_smoothness"] = (
        df["mean concavity"] * df["mean smoothness"]
    )
    return df


def prepare(random_state: int = 42):
    """Full pipeline: load -> clean -> engineer -> stratified split -> scale.

    Split: 60% train / 20% validation / 20% test, stratified on the target.
    Returns ``(X_train, X_val, X_test, y_train, y_val, y_test, feature_names,
    scaler)`` as NumPy arrays (float32 features, int64 targets).
    """
    df = add_features(clean(load_raw()))
    feature_names = [c for c in df.columns if c != "target"]
    X = df[feature_names].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=np.int64)

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.40, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=random_state, stratify=y_tmp
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names, scaler


if __name__ == "__main__":
    df = load_raw()
    print(f"raw: {df.shape[0]} rows, {df.shape[1] - 1} features")
    print(f"missing values: {int(df.isna().sum().sum())}")
    print(f"duplicates: {int(df.duplicated().sum())}")
    print(f"class counts: {df['target'].value_counts().to_dict()}")
    cleaned = add_features(clean(df))
    print(f"after cleaning + features: {cleaned.shape}")
    splits = prepare()
    print("split sizes (train/val/test):",
          len(splits[0]), len(splits[1]), len(splits[2]))
