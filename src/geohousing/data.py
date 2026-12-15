"""Data loading.

Real data: the California Housing dataset (1990 US census), fetched by
scikit-learn on first use (free, no account, ~1 MB download, then cached).
A synthetic generator with the SAME columns is provided for tests and offline
demos; it must never be used to report results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
TARGET = "MedHouseVal"  # median house value, in units of $100,000


def load_california() -> pd.DataFrame:
    from sklearn.datasets import fetch_california_housing

    return fetch_california_housing(as_frame=True).frame[FEATURES + [TARGET]]


def make_synthetic(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Synthetic data with spatial structure and California-like ranges (TESTING ONLY)."""
    rng = np.random.default_rng(seed)
    lat = rng.uniform(32.5, 42.0, n)
    lon = rng.uniform(-124.3, -114.3, n)
    inc = rng.gamma(4.0, 1.0, n).clip(0.5, 15)
    df = pd.DataFrame({
        "MedInc": inc,
        "HouseAge": rng.integers(1, 52, n).astype(float),
        "AveRooms": rng.normal(5.4, 1.2, n).clip(2, 12),
        "AveBedrms": rng.normal(1.1, 0.2, n).clip(0.5, 3),
        "Population": rng.integers(100, 5000, n).astype(float),
        "AveOccup": rng.normal(3.0, 0.7, n).clip(1, 8),
        "Latitude": lat,
        "Longitude": lon,
    })
    coast = np.exp(-((lon + 120.5 + (lat - 37) * 0.9) ** 2) / 8)
    df[TARGET] = (0.35 * inc + 1.5 * coast + 0.01 * (50 - df["HouseAge"]) + rng.normal(0, 0.3, n)).clip(0.15, 5.0)
    return df
