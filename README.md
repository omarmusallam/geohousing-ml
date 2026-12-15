# GeoHousing-ML

**Does a house-price model still work in an area it has never seen?**

An end-to-end machine-learning project in Python that predicts median house value for California census blocks, and shows why *how you validate* matters for geospatial data.

- **Spatial vs random cross-validation** – random K-fold lets neighbouring locations leak between train and test; spatial (grid-block) K-fold holds out whole areas. The gap between the two is the main result of this project.
- **Three models compared** – Ridge (baseline), Random Forest, Histogram Gradient Boosting.
- **Geographic features** – distance to major metro areas (haversine), rooms-per-bedroom.
- **Explainability** – permutation importance and a residual map showing *where* the model errs.
- **Small web UI** – enter a location and block features, get a prediction.

Everything is free: no accounts, API keys or paid services. Data is the public California Housing dataset (1990 census), downloaded once by scikit-learn.

## Results

| Model | CV | RMSE | MAE | R² |
|---|---|---|---|---|
| ridge | random | 0.709 ± 0.011 | 0.518 | 0.622 |
| ridge | spatial | 0.739 ± 0.112 | 0.541 | 0.558 |
| random_forest | random | 0.474 ± 0.010 | 0.304 | 0.831 |
| random_forest | spatial | 0.662 ± 0.094 | 0.468 | 0.642 |
| hist_gradient_boosting | random | 0.444 ± 0.009 | 0.290 | 0.852 |
| hist_gradient_boosting | spatial | 0.644 ± 0.092 | 0.462 | 0.663 |


![feature importance](results/feature_importance.png)
![residual map](results/residual_map.png)


Permutation importance on held-out areas shows that location (longitude and latitude) is the strongest predictor, followed by median income and distance to the nearest major metro area.

The residual map shows that errors are not spread evenly: some held-out areas are predicted well, while others, such as a cluster around longitude -122, are systematically under-predicted.

With random cross-validation the tree models look much better than with spatial cross-validation: the RMSE of the gradient boosting model rises from 0.444 to 0.644 when whole areas are held out.


## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export PYTHONPATH=src                                  # Windows PowerShell: $env:PYTHONPATH="src"
python -m geohousing.train                             # trains, validates, saves results/
python app/server.py                                   # open http://127.0.0.1:5000
pytest
```

`python -m geohousing.train --synthetic` runs on generated data for a quick offline smoke test. Never report synthetic numbers.

## Project layout

```
src/geohousing/  data, features, models, validation (random vs spatial CV), train
app/             Flask UI (server.py + template)
tests/           unit and end-to-end tests
results/         metrics.json, metrics.md, plots (generated)
```

## Limitations

- 1990 census data; not a valuation tool and not representative of current prices.
- Target values are capped in this dataset, which limits accuracy at the top end.
- Grid-block CV (1° cells by default) is a simple spatial scheme; cell size affects results.
- Only California is covered; the UI rejects coordinates outside it.

## Possible extensions

Spatial lag / neighbourhood features, geographically weighted models, uncertainty intervals, a Streamlit or map-based front end.

## Licence

MIT.
