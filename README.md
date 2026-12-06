# Beijing Air

We built Beijing Air for 61.501 Production-Ready ML. It predicts how much PM2.5 will be in Beijing's air an hour from now.

[Live dashboard](https://61501-production-ml-web.vercel.app) · [Project proposal](https://docs.google.com/document/d/1DQeL0jUVjMA_TFPPnkxKO1UmRZT8N-ugtZEJNLRAv_Y/edit?tab=t.0) · [Meeting notes](https://docs.google.com/document/d/1S3jY2L8xw5lr3vwtZhwCw9BT7aaQTB6FH9gQ3BMYU7A/edit?tab=t.0) · [Course outline](#course-outline)

## How the forecast works

Random forest uses 16 inputs and predicts the PM2.5 level:

- Six air pollution and six weather variables from the current hour.
- PM2.5 from 1, 3, and 24 hours ago, plus the average over the last 24 hours.

Linear regression and gradient boosting use 28 inputs and predict the change from the current PM2.5, which is added back to give the forecast: the 16 above, the one-hour change of each pollutant, and the Beijing hour of day and day of week. Gradient boosting's settings were tuned in `backend/experiments.py`. The extra seven lags and statistics tried in the cross-validation study added nothing, so they are not used.

The boosted ensemble averages a second gradient boosting model with extra trees on 52 inputs: the 28 above plus longer pollutant changes, a few ratios, the weather forecast for the target hour and the day of year. LightGBM and a tuned random forest were also tried and are not served.

The dashboard shows all four next-hour predictions, each model's error on a held-out year, and a rerun of the past 24 completed hours against CAMS PM2.5 estimates.

Each forecast is labelled with its PM2.5 band from China's HJ 633-2012 index, with suggested activities for the next hour. Chart lines can be switched on and off per model.

A second tab, **Training & evaluation**, shows the data splits, validation scores, held-out errors by month and pollution level, and the dimension-reduction results.

We train on Beijing air quality and weather data from January 2024 to August 2025, choose settings on September to November 2025, refit on both, and test on December 2025 to November 2026. Successful training runs include a copy of the data in the `evaluation` artifact. [Open-Meteo air quality](https://open-meteo.com/en/docs/air-quality-api) · [Open-Meteo weather archive](https://open-meteo.com/en/docs/historical-forecast-api) · [Training runs](https://github.com/iWolf22/61.501-Production-ML-Final-Project/actions/workflows/train-and-release.yml)

## Model development

- [`notebooks/eda_feature_engineering.ipynb`](notebooks/eda_feature_engineering.ipynb) — data exploration and dimensionality of the 35 candidate features.
- [`notebooks/model_training.ipynb`](notebooks/model_training.ipynb) — dimension reduction across the models in [`backend/experiments.py`](backend/experiments.py).
- [`backend/improve.py`](backend/improve.py) — the search for extra inputs, tuning, and model averaging.
- [`notebooks/archive/`](notebooks/archive/) — earlier versions, kept for their saved results.

## Architecture

- The Next.js dashboard uses Material UI and Tailwind CSS. It sends one request to Flask for the forecast and the replay.
- Flask fetches hourly inputs from Open-Meteo and runs the four models through `POST /inference`.
- On pushes to `main`, GitHub Actions runs the checks, trains the models, and deploys Flask with the model bundle. Next.js deploys after Flask passes its checks. Both apps run on Vercel, the API as a container built from [`backend/Dockerfile.vercel`](backend/Dockerfile.vercel). [Workflow](.github/workflows/train-and-release.yml)

## Repository layout

- [`web/app/`](web/app/) — Dashboard, charts, and styles.
- [`backend/`](backend/) — Flask API, Open-Meteo client, model training, and evaluation.
- [`backend/tests/`](backend/tests/) — Forecast tests.
- [`.github/`](.github/) — Training and deployment workflow.
- [`vercel.json`](vercel.json) — Disables Vercel's direct Git builds.

## Evaluate a model

Evaluate every prediction column in the available held-out test set:

```bash
cd backend
python evaluate.py --list-models
python evaluate.py --all
```

The harness prefers `evaluation/held-out.csv` from a current training run and
falls back to the checked-in `results/held-out-predictions.csv`. It prints the
main regression metrics and writes one
`evaluation/<model>-summary.json`. The JSON includes MAE, RMSE, MSE, R²,
bias, error percentiles, deterministic bootstrap confidence intervals, and
improvement over the persistence baseline. Use `--model` for one available
column, or use `--input`, `--output-dir`, `--bootstrap-samples`, and `--seed`
to customize a run.

## Course outline

The project includes an ML pipeline, model comparisons, and held-out evaluation. The course also requires a report and presentation. [Course PDF (local copy)](Project%20Instructions-%20PML%202026.pdf)
