"""Cleaning steps copied from Recipe_DL.ipynb so figures use the same 895 rows."""

from pathlib import Path

import pandas as pd

SEED = 8


def load_clean(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["high_traffic"] = df["high_traffic"].fillna("Low")
    df = df.dropna()
    df["category"] = df["category"].str.split(" Breast").str.get(0)
    df["servings"] = df["servings"].str.strip(" ").str.get(0).astype(int)
    df["traffic_encoded"] = df["high_traffic"].map({"Low": 0, "High": 1})
    return df


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    data = pd.get_dummies(df, columns=["category"], drop_first=True, dtype=int)
    return data.drop(["recipe", "high_traffic"], axis=1)
