import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]

import numpy as np
import pandas as pd

from geohousing.data import FEATURES, TARGET, make_synthetic
from geohousing.features import add_features, haversine_km, spatial_blocks
from geohousing.models import candidate_models
from geohousing.train import main as train_main
from geohousing.validation import cross_validate, scores


def test_haversine_known_distance():
    # Los Angeles -> San Francisco is roughly 560 km
    d = float(haversine_km(34.05, -118.25, 37.77, -122.42))
    assert 540 < d < 580


def test_features_added_without_mutating_input():
    df = make_synthetic(50)
    before = df.copy()
    out = add_features(df)
    pd.testing.assert_frame_equal(df, before)
    assert {"RoomsPerBedroom", "DistKm_NearestMetro"} <= set(out.columns)
    assert (out["DistKm_NearestMetro"] <= out["DistKm_LosAngeles"]).all()


def test_spatial_blocks_group_nearby_points():
    df = pd.DataFrame({"Latitude": [34.1, 34.9, 36.5], "Longitude": [-118.2, -118.9, -120.1]})
    g = spatial_blocks(df, 1.0)
    assert g[0] == g[1] and g[0] != g[2]


def test_spatial_cv_never_shares_blocks_between_train_and_test():
    from sklearn.model_selection import GroupKFold
    df = add_features(make_synthetic(400))
    g = spatial_blocks(df)
    for tr, te in GroupKFold(5).split(df, groups=g):
        assert not set(g[tr]) & set(g[te])


def test_cross_validate_runs_both_schemes():
    df = add_features(make_synthetic(600))
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    m = candidate_models()["ridge"]
    for scheme in ("random", "spatial"):
        r = cross_validate(m, X, y, scheme, spatial_blocks(df), n_splits=3)
        assert r["rmse"]["mean"] > 0 and r["r2"]["mean"] <= 1


def test_scores_perfect():
    s = scores(pd.Series([1.0, 2.0]), np.array([1.0, 2.0]))
    assert s["rmse"] == 0 and s["r2"] == 1


def test_train_pipeline_and_app(tmp_path):
    res = train_main(["--synthetic", "--out", str(tmp_path), "--splits", "3"])
    for f in ("model.joblib", "metrics.json", "metrics.md", "feature_importance.png", "residual_map.png"):
        assert (tmp_path / f).exists()
    assert res["best_by_spatial_rmse"] in res["cv"]

    from server import create_app, FIELDS
    client = create_app(tmp_path / "model.joblib").test_client()
    assert client.get("/").status_code == 200
    form = {k: v[1] for k, v in FIELDS.items()}
    html = client.post("/", data=form).get_data(as_text=True)
    assert "Predicted median value" in html
    form["Latitude"] = 10
    assert "outside California" in client.post("/", data=form).get_data(as_text=True)
    form["Latitude"] = "abc"
    assert "valid number" in client.post("/", data=form).get_data(as_text=True)
