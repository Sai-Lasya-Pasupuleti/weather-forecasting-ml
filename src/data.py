"""Load the NOAA data, build features, and split by date."""
import numpy as np
import pandas as pd

TARGET = "target"  # tomorrow's high temperature (F)
TRAIN_END = "2021-12-31"  # learn from 2015-2021
VAL_END = "2022-12-31"  # tune on 2022, test on 2023-2024


def load_data(path):
    """Read the raw CSV and return one row per day, sorted by date."""
    df = pd.read_csv(path, parse_dates=["DATE"]).set_index("DATE").sort_index()
    df = df[["TMAX", "TMIN", "PRCP", "SNOW", "AWND"]].asfreq("D")
    # Rain and snow gaps become 0. Other gaps use the last known value,
    # never a future one.
    df[["PRCP", "SNOW"]] = df[["PRCP", "SNOW"]].fillna(0)
    return df.ffill()


def make_features(df):
    """Build features from today and earlier to predict tomorrow's high."""
    out = pd.DataFrame(index=df.index)
    # Today's weather
    for col in ["TMAX", "TMIN", "PRCP", "AWND"]:
        out[f"{col.lower()}_today"] = df[col]
    out["temp_range"] = df["TMAX"] - df["TMIN"]
    out["tmax_change"] = df["TMAX"].diff()
    # Highs from previous days
    for lag in [1, 2, 3, 6]:
        out[f"tmax_lag{lag}"] = df["TMAX"].shift(lag)
    # Rolling statistics that end today
    for window in [3, 7, 14, 30]:
        out[f"tmax_mean{window}"] = df["TMAX"].rolling(window).mean()
    out["tmax_std7"] = df["TMAX"].rolling(7).std()
    out["prcp_sum7"] = df["PRCP"].rolling(7).sum()
    # Season of the day being predicted, as a circle so Dec 31 is next to Jan 1
    day = (df.index + pd.Timedelta(days=1)).dayofyear
    out["season_sin"] = np.sin(2 * np.pi * day / 365.25)
    out["season_cos"] = np.cos(2 * np.pi * day / 365.25)
    out[TARGET] = df["TMAX"].shift(-1)
    return out.dropna()


def split_by_date(data):
    """Split into train, validation, and test sets without shuffling.

    A row's target is the next day, so each set ends one day early. That keeps
    a target from landing in the following period.
    """
    target_date = data.index + pd.Timedelta(days=1)
    train = data[target_date <= TRAIN_END]
    val = data[(target_date > TRAIN_END) & (target_date <= VAL_END)]
    test = data[target_date > VAL_END]
    return train, val, test


def rmse(actual, predicted):
    """Typical error in degrees F. Large misses count more."""
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mae(actual, predicted):
    """Average error in degrees F."""
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))
