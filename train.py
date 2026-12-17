"""Train and compare the price models, then save what the dashboard needs.

Run:  python train.py            (needs car_prices.csv in this folder, about five minutes)
"""
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from pricing import CAT_FEATURES, FEATURES, TARGET, categories_of, clean, for_boosting, make_preprocessor

SEED = 42
SMALL = 48_000  # the simpler models are too slow on every row


def score(name, rows, actual, predicted):
    share = np.abs(predicted - actual) / actual
    return {"Model": name, "Trained on": rows, "MAE": mean_absolute_error(actual, predicted),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))), "R2": r2_score(actual, predicted),
            "Median % error": float(np.median(share) * 100), "Within 10%": float((share <= 0.10).mean() * 100)}


def main():
    raw = pd.read_csv("car_prices.csv")
    data = clean(raw)
    train, rest = train_test_split(data, test_size=0.2, random_state=SEED)
    check, test = train_test_split(rest, test_size=0.5, random_state=SEED)
    actual = test[TARGET].to_numpy()

    rows = [score("Median price", len(train), actual, np.full(len(test), train[TARGET].median()))]
    small = train.sample(SMALL, random_state=SEED)
    for name, reg in {
        "Linear regression": Ridge(alpha=1.0),
        "KNN": KNeighborsRegressor(n_neighbors=7, weights="distance"),
        "Random forest": RandomForestRegressor(60, min_samples_leaf=2, max_features=0.3, random_state=SEED, n_jobs=-1),
    }.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", reg)]).fit(small[FEATURES], small[TARGET])
        rows.append(score(name, len(small), actual, pipe.predict(test[FEATURES])))
        print(rows[-1], flush=True)

    # The model learns the log of the price, so a 10% miss counts the same on a cheap and an expensive car.
    levels = categories_of(train)
    model = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.08, num_leaves=127, min_child_samples=40, subsample=0.9,
                              subsample_freq=1, colsample_bytree=0.8, cat_smooth=20, random_state=SEED, n_jobs=-1, verbose=-1)
    model.fit(for_boosting(train, levels), np.log(train[TARGET]))
    predict = lambda df: np.exp(model.predict(for_boosting(df, levels)))
    p_test = predict(test)
    rows.append(score("Gradient boosting", len(train), actual, p_test))
    print(rows[-1], flush=True)

    # Price range: how far off the model was on cars it never saw, for cars in the same price band.
    p_check = predict(check)
    ratio = check[TARGET].to_numpy() / p_check
    edges = np.quantile(p_check, np.linspace(0, 1, 11)[1:-1])
    band = np.digitize(p_check, edges)
    ranges = [[float(np.quantile(ratio[band == b], q)) for q in (0.1, 0.9)] for b in range(10)]
    at = np.array(ranges)[np.digitize(p_test, edges)]
    coverage = float(((actual >= p_test * at[:, 0]) & (actual <= p_test * at[:, 1])).mean() * 100)

    gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
    by_make = pd.DataFrame({"make": test["make"], "miss": np.abs(p_test - actual) / actual * 100}).groupby("make")["miss"].agg(["median", "count"])
    metrics = {"rows": rows, "coverage": coverage, "raw_rows": len(raw), "clean_rows": len(data), "train_rows": len(train), "test_rows": len(test),
               "importance": (gain / gain.sum()).to_dict(), "by_make": by_make[by_make["count"] >= 400]["median"].sort_values().to_dict()}
    json.dump(metrics, open("metrics.json", "w"), indent=1)
    joblib.dump({"booster": model.booster_.model_to_string(), "levels": levels, "edges": edges.tolist(), "ranges": ranges}, "price_model.joblib", compress=("xz", 6))
    shown = np.random.RandomState(SEED).choice(len(test), 2500, replace=False)
    pd.DataFrame({"actual": actual[shown], "predicted": p_test[shown].round()}).to_csv("test_predictions.csv", index=False)
    data[[*FEATURES, "year", "sale_year", TARGET]].astype({"odometer": int, "car_age": int, "sale_year": int, TARGET: int}).sample(90_000, random_state=1).to_csv("sales.csv.gz", index=False)

    # Choices for the dashboard: only cars the data knows well enough
    common = data.groupby(["make", "model"]).filter(lambda g: len(g) >= 40)
    catalog = {}
    for (make, name), g in common.groupby(["make", "model"]):
        top = lambda c, n: [v for v, k in g[c].value_counts().head(n).items() if k >= 8]
        catalog.setdefault(make, {})[name] = {"n": len(g), "trim": top("trim", 12), "body": top("body", 6), "transmission": top("transmission", 2),
                                              "age": int(g["car_age"].median()), "max_age": int(g["car_age"].quantile(0.98)), "odometer": int(g["odometer"].median())}
    json.dump(catalog, open("catalog.json", "w"))
    print("coverage", round(coverage, 1), metrics["importance"], metrics["by_make"])


if __name__ == "__main__":
    main()
