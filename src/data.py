"""Data loading and feature engineering."""
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

TARGET = "MedHouseVal"  # median house value in units of $100,000


def load_data(synthetic: bool = False) -> pd.DataFrame:
    """Load the California Housing dataset (downloaded automatically on first run).

    Use synthetic=True to generate fake data for offline testing.
    """
    if synthetic:
        return _make_synthetic()
    bunch = fetch_california_housing(as_frame=True)
    return bunch.frame


def _make_synthetic(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "MedInc": rng.gamma(4, 1, n),
        "HouseAge": rng.integers(1, 52, n).astype(float),
        "AveRooms": rng.normal(5.4, 1.2, n).clip(2, 12),
        "AveBedrms": rng.normal(1.1, 0.2, n).clip(0.7, 3),
        "Population": rng.integers(100, 5000, n).astype(float),
        "AveOccup": rng.normal(3, 0.6, n).clip(1, 8),
        "Latitude": rng.uniform(32.5, 42, n),
        "Longitude": rng.uniform(-124.3, -114.3, n),
    })
    df[TARGET] = (0.45 * df.MedInc + 0.01 * df.AveRooms - 0.02 * df.AveOccup
                  + rng.normal(0, 0.3, n) + 0.5).clip(0.15, 5)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create extra features. Used both in training and in the web app."""
    out = df.copy()
    out["BedroomRatio"] = out["AveBedrms"] / out["AveRooms"]
    out["PeoplePerRoom"] = out["AveOccup"] / out["AveRooms"]
    out["IncomePerRoom"] = out["MedInc"] / out["AveRooms"]
    # Distance to San Francisco and Los Angeles (rough degrees) - coastal metro proxy
    out["DistSF"] = np.hypot(out["Latitude"] - 37.77, out["Longitude"] + 122.42)
    out["DistLA"] = np.hypot(out["Latitude"] - 34.05, out["Longitude"] + 118.24)
    return out
