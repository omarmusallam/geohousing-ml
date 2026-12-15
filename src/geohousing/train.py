"""Train, validate (random vs spatial CV), explain and save artefacts.

  python -m geohousing.train                 # real California data (needs one-time download)
  python -m geohousing.train --synthetic     # offline smoke test ONLY, never report these numbers
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit

from .data import TARGET, load_california, make_synthetic
from .features import add_features, spatial_blocks
from .models import candidate_models
from .validation import cross_validate, scores


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--cell-deg", type=float, default=1.0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = make_synthetic() if a.synthetic else load_california()
    df = add_features(raw)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    groups = spatial_blocks(df, a.cell_deg)

    results = {"data": "SYNTHETIC (smoke test only)" if a.synthetic else "California Housing (sklearn)",
               "n_rows": int(len(df)), "n_spatial_blocks": int(len(set(groups))), "cv": {}}
    for name, model in candidate_models().items():
        results["cv"][name] = {
            "random": cross_validate(model, X, y, "random", n_splits=a.splits),
            "spatial": cross_validate(model, X, y, "spatial", groups, n_splits=a.splits),
        }
        print(f"{name}: done")

    best = min(results["cv"], key=lambda n: results["cv"][n]["spatial"]["rmse"]["mean"])
    results["best_by_spatial_rmse"] = best

    # Hold out whole spatial blocks for the explanation plots.
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(X, y, groups))
    model = clone(candidate_models()[best]).fit(X.iloc[tr], y.iloc[tr])
    pred = model.predict(X.iloc[te])
    results["holdout_blocks"] = scores(y.iloc[te], pred)

    imp = permutation_importance(model, X.iloc[te], y.iloc[te], n_repeats=5, random_state=42,
                                 scoring="neg_root_mean_squared_error")
    order = imp.importances_mean.argsort()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(X.columns[order], imp.importances_mean[order], xerr=imp.importances_std[order])
    ax.set_xlabel("Increase in RMSE when feature is shuffled")
    ax.set_title(f"Permutation importance ({best}, held-out areas)")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)

    te_df = df.iloc[te]
    resid = y.iloc[te].to_numpy() - pred
    fig, ax = plt.subplots(figsize=(6, 6))
    sc = ax.scatter(te_df["Longitude"], te_df["Latitude"], c=resid, s=6, cmap="coolwarm", vmin=-1.5, vmax=1.5)
    fig.colorbar(sc, label="Actual - predicted ($100k)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_title("Where does the model err? (held-out areas)")
    fig.tight_layout(); fig.savefig(out / "residual_map.png", dpi=150); plt.close(fig)

    final = clone(candidate_models()[best]).fit(X, y)
    joblib.dump({"model": final, "columns": list(X.columns), "name": best}, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = ["| Model | CV | RMSE | MAE | R² |", "|---|---|---|---|---|"]
    for n, r in results["cv"].items():
        for s in ("random", "spatial"):
            m = r[s]
            lines.append(f"| {n} | {s} | {m['rmse']['mean']:.3f} ± {m['rmse']['std']:.3f} | "
                         f"{m['mae']['mean']:.3f} | {m['r2']['mean']:.3f} |")
    (out / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return results


if __name__ == "__main__":
    main()
