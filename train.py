"""Train and compare the price models, then save the best one for the app.

Run:  python train.py            (needs car_prices.csv in this folder)
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from pricing import CAT_FEATURES, FEATURES, TARGET, clean, make_preprocessor

SEED = 42
SAMPLE = 60_000


def candidates():
    return {
        "Baseline (median)": DummyRegressor(strategy="median"),
        "Linear Regression (ridge)": Ridge(alpha=1.0),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=7, weights="distance"),
        "Random Forest": RandomForestRegressor(
            n_estimators=60, min_samples_leaf=2, max_features=0.3, random_state=SEED, n_jobs=-1
        ),
    }


def main():
    raw = pd.read_csv("car_prices.csv")
    data = clean(raw)
    sample = data.sample(SAMPLE, random_state=SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        sample[FEATURES], sample[TARGET], test_size=0.2, random_state=SEED
    )
    rows, fitted, preds = [], {}, {}
    for name, reg in candidates().items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", reg)])
        cv = cross_val_score(pipe, X_train, y_train, cv=3, scoring="r2").mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R2 (Test)": r2_score(y_test, pred),
            "R2 (Train)": r2_score(y_train, pipe.predict(X_train)),
            "R2 (CV)": cv,
            "Median % error": float(np.median(np.abs(pred - y_test) / y_test) * 100),
        })
        fitted[name], preds[name] = pipe, pred
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)

    # Chosen on cross-validation, so the test set stays a fair check.
    best = max(rows, key=lambda r: r["R2 (CV)"])["Model"]
    forest = fitted["Random Forest"]
    importance = {}
    for col, val in zip(forest["prep"].get_feature_names_out(), forest["model"].feature_importances_):
        col = col.split("__", 1)[1]
        group = next((c for c in CAT_FEATURES if col.startswith(c + "_")), col)
        importance[group] = importance.get(group, 0.0) + float(val)
    joblib.dump(fitted[best], "price_model.joblib", compress=("xz", 3))
    shown = y_test.sample(2000, random_state=SEED).index
    check = pd.DataFrame({"actual": y_test, "predicted": preds[best]}, index=y_test.index).loc[shown]
    check.round(0).to_csv("test_predictions.csv", index=False)
    data[FEATURES + [TARGET]].sample(5000, random_state=1).to_csv("sample_cars.csv", index=False)
    with open("metrics.json", "w") as f:
        json.dump({"best": best, "rows": rows, "importance": importance, "raw_rows": len(raw),
                   "clean_rows": len(data), "train_rows": len(X_train), "test_rows": len(X_test)}, f, indent=1)
    print("Best model:", best)


if __name__ == "__main__":
    main()
