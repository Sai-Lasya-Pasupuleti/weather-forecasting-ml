"""Five forecasting models. Each function tunes on validation data, refits on
train + validation, and returns (test predictions, chosen settings)."""
import itertools

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

from src.data import TARGET, TRAIN_END, VAL_END, rmse

SEED = 42
torch.set_num_threads(1)


def _xy(data):
    return data.drop(columns=TARGET), data[TARGET]


def _tune(make_model, grid, train, val, test):
    """Try every setting, keep the lowest validation RMSE, then refit."""
    (x_train, y_train), (x_val, y_val) = _xy(train), _xy(val)
    options = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    scores = [
        rmse(y_val, make_model(**o).fit(x_train, y_train).predict(x_val)) for o in options
    ]
    best = options[int(np.argmin(scores))]
    x_all, y_all = _xy(pd.concat([train, val]))
    return make_model(**best).fit(x_all, y_all).predict(_xy(test)[0]), best


def linear_regression(train, val, test):
    return _tune(LinearRegression, {}, train, val, test)


def random_forest(train, val, test):
    def make(**settings):
        return RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=4, **settings)

    grid = {"min_samples_leaf": [5, 10, 20], "max_features": [0.3, 0.6]}
    return _tune(make, grid, train, val, test)


def xgboost(train, val, test):
    def make(**settings):
        return XGBRegressor(subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1, **settings)

    grid = {"max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1], "n_estimators": [100, 200, 400]}
    return _tune(make, grid, train, val, test)


def _seasonal_curve(temps, fit_end):
    """Fit a smooth yearly temperature curve using data up to fit_end only."""
    angle = 2 * np.pi * temps.index.dayofyear.to_numpy() / 365.25
    waves = np.column_stack([f(k * angle) for k in (1, 2) for f in (np.sin, np.cos)])
    known = temps.index <= fit_end
    fitted = LinearRegression().fit(waves[known], temps[known])
    return pd.Series(fitted.predict(waves), index=temps.index)


def arima(daily, val, test):
    """ARIMA on how far each day is from its seasonal normal.

    Coefficients are learned once. Each forecast is one day ahead and uses
    actual temperatures only up to the day before.
    """
    temps = daily["TMAX"]

    def forecast(order, fit_end):
        normal = _seasonal_curve(temps, fit_end)
        unusual = temps - normal
        fitted = ARIMA(unusual[:fit_end], order=order, trend="n").fit()
        return fitted.apply(unusual).predict() + normal

    def pick(series, data):
        return series.reindex(data.index + pd.Timedelta(days=1)).to_numpy()

    orders = [(1, 0, 0), (2, 0, 0), (3, 0, 0), (1, 0, 1), (2, 0, 1)]
    scores = [rmse(val[TARGET], pick(forecast(o, TRAIN_END), val)) for o in orders]
    best = orders[int(np.argmin(scores))]
    return pick(forecast(best, VAL_END), test), {"order": best}


class _LSTMNet(torch.nn.Module):
    def __init__(self, n_inputs, hidden=32):
        super().__init__()
        self.lstm = torch.nn.LSTM(n_inputs, hidden, batch_first=True)
        self.out = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        steps, _ = self.lstm(x)
        return self.out(steps[:, -1]).squeeze(-1)


LSTM_COLUMNS = ["tmax_today", "tmin_today", "prcp_today", "awnd_today", "season_sin", "season_cos"]


def lstm(data, train, val, test, days=14, max_epochs=60, patience=8):
    """LSTM that reads the last 14 days in order. Uses early stopping."""

    def sequences(rows, scaler, y_mean, y_std):
        values = scaler.transform(data[LSTM_COLUMNS])
        ends = data.index.get_indexer(rows.index)
        keep = ends >= days - 1
        x = np.stack([values[e - days + 1 : e + 1] for e in ends[keep]])
        y = (rows[TARGET].to_numpy()[keep] - y_mean) / y_std
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    def fit(fit_rows, epochs, watch=None):
        torch.manual_seed(SEED)
        scaler = StandardScaler().fit(fit_rows[LSTM_COLUMNS])
        stats = (fit_rows[TARGET].mean(), fit_rows[TARGET].std())
        x, y = sequences(fit_rows, scaler, *stats)
        net = _LSTMNet(x.shape[2])
        optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
        best_score, best_epoch = float("inf"), epochs
        for epoch in range(1, epochs + 1):
            net.train()
            for batch in torch.randperm(len(x)).split(64):
                optimizer.zero_grad()
                torch.nn.functional.mse_loss(net(x[batch]), y[batch]).backward()
                optimizer.step()
            if watch is not None:
                score = rmse(watch[TARGET], predict(net, watch, scaler, stats))
                if score < best_score:
                    best_score, best_epoch = score, epoch
                elif epoch - best_epoch >= patience:
                    break
        return net, scaler, stats, best_epoch

    def predict(net, rows, scaler, stats):
        net.eval()
        with torch.no_grad():
            return net(sequences(rows, scaler, *stats)[0]).numpy() * stats[1] + stats[0]

    *_, epochs = fit(train, max_epochs, watch=val)
    net, scaler, stats, _ = fit(pd.concat([train, val]), epochs)
    return predict(net, test, scaler, stats), {"days": days, "epochs": epochs}
