"""Minimal Flask UI: enter a location and house-block features, get a predicted median value.

Run after training:  python app/server.py   ->  http://127.0.0.1:5000
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import pandas as pd
from flask import Flask, render_template, request

from geohousing.features import add_features

FIELDS = {  # name: (label, default)
    "MedInc": ("Median income (x $10k)", 3.9), "HouseAge": ("Median house age (years)", 29),
    "AveRooms": ("Average rooms", 5.4), "AveBedrms": ("Average bedrooms", 1.1),
    "Population": ("Block population", 1425), "AveOccup": ("Average occupants", 3.0),
    "Latitude": ("Latitude", 34.05), "Longitude": ("Longitude", -118.25),
}


def create_app(model_path: Path = ROOT / "results" / "model.joblib") -> Flask:
    app = Flask(__name__)
    bundle = joblib.load(model_path) if Path(model_path).exists() else None

    @app.route("/", methods=["GET", "POST"])
    def index():
        values = {k: v[1] for k, v in FIELDS.items()}
        prediction, error = None, None
        if request.method == "POST":
            try:
                values = {k: float(request.form[k]) for k in FIELDS}
                if not (32 <= values["Latitude"] <= 43 and -125 <= values["Longitude"] <= -114):
                    error = "Location is outside California; the model was trained only there."
                elif bundle is None:
                    error = "No trained model found. Run: python -m geohousing.train"
                else:
                    row = add_features(pd.DataFrame([values]))[bundle["columns"]]
                    prediction = float(bundle["model"].predict(row)[0]) * 100_000
            except (KeyError, ValueError):
                error = "Please enter a valid number in every field."
        return render_template("index.html", fields=FIELDS, values=values, prediction=prediction,
                               error=error, model_name=bundle["name"] if bundle else None)

    return app


if __name__ == "__main__":
    create_app().run(debug=False)
