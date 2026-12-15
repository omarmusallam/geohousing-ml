"""Feature engineering and spatial block assignment."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Approximate centres of three large metro areas (lat, lon) - a simple, transparent spatial feature.
CITIES = {"LosAngeles": (34.05, -118.25), "SanFrancisco": (37.77, -122.42), "SanDiego": (32.72, -117.16)}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["RoomsPerBedroom"] = out["AveRooms"] / out["AveBedrms"]
    dists = []
    for name, (la, lo) in CITIES.items():
        out[f"DistKm_{name}"] = haversine_km(out["Latitude"], out["Longitude"], la, lo)
        dists.append(out[f"DistKm_{name}"])
    out["DistKm_NearestMetro"] = np.minimum.reduce(dists)
    return out


def spatial_blocks(df: pd.DataFrame, cell_deg: float = 1.0) -> np.ndarray:
    """Integer id of the cell_deg x cell_deg grid square each row falls in."""
    key = (np.floor(df["Latitude"] / cell_deg).astype(int).astype(str) + "_"
           + np.floor(df["Longitude"] / cell_deg).astype(int).astype(str))
    return pd.factorize(key)[0]
