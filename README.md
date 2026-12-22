# Weather Forecasting with Five ML Models

Predicts tomorrow's high temperature in Baltimore from ten years of NOAA weather data, and compares five models to see which does it best.

![Test error by model](figures/model_comparison.png)

## Results

Scores are for 2023 and 2024, two years the models never saw during training or tuning.

| Model | RMSE (°F) | MAE (°F) | RMSE vs. baseline |
|---|---|---|---|
| **LSTM** | **6.28** | **4.92** | **-15.8%** |
| XGBoost | 6.37 | 4.97 | -14.5% |
| Random Forest | 6.47 | 5.05 | -13.1% |
| Linear Regression | 6.51 | 5.06 | -12.6% |
| ARIMA | 6.71 | 5.17 | -9.9% |
| Baseline: same as today | 7.45 | 5.63 | |

- The LSTM had the lowest error, but only by a little. It beat XGBoost with all five random seeds, by about 0.06 °F on average. Across those seeds, it improved on the baseline by 15.3%.
- Linear Regression came close to the complex models, so most of the gain comes from the features.
- April is the hardest month to predict (8.6 °F RMSE). July and August are the easiest (4.3 °F).

![Forecast vs. actual](figures/forecast_vs_actual.png)

## How it works

1. **Data:** 3,653 daily records from BWI Airport, 2015 to 2024: high, low, rain, snow, and wind.
2. **Features:** 18 inputs, including recent highs, rolling averages, 7-day rainfall, and the time of year.
3. **Split by date:** train on 2015 to 2021, tune on 2022, test on 2023 and 2024. A random split would let the models learn from the future.
4. **Models:** Linear Regression, Random Forest, XGBoost, ARIMA, and an LSTM built in PyTorch. ARIMA uses past highs only, and the LSTM reads the last 14 days in order.

## Run it

Requires Python 3.9 (the version it was tested with). On a Mac, XGBoost may also need `brew install libomp`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook weather_forecasting.ipynb
```

Run the tests with `python -m pytest`. One of them changes all future weather and checks that today's features stay the same, which catches data leakage.

## Files

| Path | What it holds |
|---|---|
| `weather_forecasting.ipynb` | Full analysis with charts and conclusions |
| `src/data.py` | Loading, features, date split, and error metrics |
| `src/models.py` | The five models |
| `tests/test_data.py` | Tests for the data, features, and split |
| `data/bwi_daily_raw.csv` | NOAA data, unchanged |

## Limits and next steps

- It uses one station, so it can't see weather fronts coming. Nearby stations to the west and air pressure data could help.
- It predicts one day ahead only.

**Data source:** [NOAA NCEI Daily Summaries](https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries&stations=USW00093721&startDate=2015-01-01&endDate=2024-12-31&dataTypes=TMAX,TMIN,PRCP,AWND,SNOW&units=standard&format=csv&includeStationName=true), station USW00093721.
