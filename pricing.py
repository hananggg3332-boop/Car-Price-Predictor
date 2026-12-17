"""Data cleaning and model pipelines for the used-car selling price project."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "sellingprice"
NUM_FEATURES = ["car_age", "odometer", "condition"]
CAT_FEATURES = ["make", "model", "trim", "body", "transmission"]
FEATURES = NUM_FEATURES + CAT_FEATURES
# mmr is the auction house's own price estimate, so using it would hand the model the answer.
# year is left out because car_age already carries it.


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["sale_year"] = pd.to_numeric(
        df["saledate"].astype(str).str.extract(r"\b((?:19|20)\d{2})\b")[0], errors="coerce"
    )
    df = df.dropna(subset=["year", "sale_year", "odometer", "condition", TARGET, "make", "model"])
    # Grades run from 1.0 to 5.0. The file stores 2.8 as 28 but leaves 3.0 as 3, so bring both to one scale.
    df["condition"] = np.where(df["condition"] <= 5, df["condition"] * 10, df["condition"])
    df["car_age"] = (df["sale_year"] - df["year"]).clip(lower=0)
    # 1 and 999999 are placeholder mileages, and prices under $300 are typing errors or scrap sales.
    df = df[df["odometer"].between(2, 500_000) & df[TARGET].between(300, 200_000)].copy()
    for col in CAT_FEATURES:
        df[col] = df[col].astype("string").str.strip().str.lower().astype(object)
        df[col] = df[col].where(df[col].notna(), np.nan)
    df["transmission"] = df["transmission"].where(df["transmission"].isin(["automatic", "manual"]), np.nan)
    # The same car can be sold more than once. Keeping one sale stops it landing in both train and test.
    return df.drop_duplicates("vin", keep="last").reset_index(drop=True)


def make_preprocessor(min_frequency: int = 20) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_FEATURES),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency)),
        ]), CAT_FEATURES),
    ])


def categories_of(df: pd.DataFrame) -> dict:
    return {c: sorted(df[c].dropna().unique().tolist()) for c in CAT_FEATURES}


def for_boosting(df: pd.DataFrame, levels: dict) -> pd.DataFrame:
    """Columns in the order the boosting model expects. A value it never saw becomes missing."""
    out = df[NUM_FEATURES].astype(float)
    for c in CAT_FEATURES:
        out[c] = pd.Categorical(df[c], categories=levels[c])
    return out[FEATURES]
