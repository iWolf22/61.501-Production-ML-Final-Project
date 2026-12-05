# Beijing Air

We built Beijing Air for 61.501 Production-Ready ML. It predicts how much PM2.5 will be in Beijing's air an hour from now.

[Live dashboard](https://61501-production-ml-web.vercel.app) · [Project proposal](https://docs.google.com/document/d/1DQeL0jUVjMA_TFPPnkxKO1UmRZT8N-ugtZEJNLRAv_Y/edit?tab=t.0) · [Meeting notes](https://docs.google.com/document/d/1S3jY2L8xw5lr3vwtZhwCw9BT7aaQTB6FH9gQ3BMYU7A/edit?tab=t.0) · [Course outline](#course-outline)

## How the forecast works

Random forest and linear regression use the same 16 inputs and predict the PM2.5 level:

- Six air pollution and six weather variables from the current hour.
- PM2.5 from 1, 3, and 24 hours ago, plus the average over the last 24 hours.

The tuned LightGBM, gradient boosting and random forest from `experiments.py` use the 16 inputs above plus one-hour pollutant changes and the clock (28 inputs), and predict the change from the current PM2.5. LightGBM needs the OpenMP system library; where it is missing, only that model shows as unavailable.

The boosted ensemble averages gradient boosting and extra trees. It predicts the change from the current PM2.5 from 52 inputs:

- The 16 above.
- Changes in each pollutant over the last hour, the last three hours, and the hour before last.
- The share of PM2.5 in PM10, the gap from the 24-hour mean, and the gap between temperature and dew point.
- The weather forecast for the target hour.
- Beijing hour of day, day of week, and day of year.

Each forecast is labelled with its PM2.5 band from China's HJ 633-2012 index, with suggested activities for the next hour. Chart lines can be switched on and off per model.

A second tab, **Training & evaluation**, shows the data splits, validation scores, held-out errors by month and pollution level, and the dimension-reduction results.

The dashboard shows all six next-hour predictions, each model's error on a held-out year, and a rerun of the past 24 completed hours against CAMS PM2.5 estimates.

We train on Beijing air quality and weather data from January 2024 to August 2025, choose settings on September to November 2025, refit on both, and test on December 2025 to November 2026. Successful training runs include a copy of the data in the `evaluation` artifact. [Open-Meteo air quality](https://open-meteo.com/en/docs/air-quality-api) · [Open-Meteo weather archive](https://open-meteo.com/en/docs/historical-forecast-api) · [Training runs](https://github.com/iWolf22/61.501-Production-ML-Final-Project/actions/workflows/train-and-release.yml)

## Model development

- [`notebooks/eda_feature_engineering.ipynb`](notebooks/eda_feature_engineering.ipynb) — data exploration and dimensionality of the 35 candidate features.
- [`notebooks/model_training.ipynb`](notebooks/model_training.ipynb) — dimension reduction across the models in [`backend/experiments.py`](backend/experiments.py).
- [`backend/improve.py`](backend/improve.py) — the search for extra inputs, tuning, and model averaging.
- [`notebooks/archive/`](notebooks/archive/) — earlier versions, kept for their saved results.

## Architecture

- The Next.js dashboard uses Material UI and Tailwind CSS. It sends one request to Flask for the forecast and the replay.
- Flask fetches hourly inputs from Open-Meteo and runs the six models through `POST /inference`.
- On pushes to `main`, GitHub Actions runs the checks, trains the models, and deploys Flask with the model bundle. Next.js deploys after Flask passes its checks. Both apps run on Vercel. [Workflow](.github/workflows/train-and-release.yml)

## Repository layout

- [`web/app/`](web/app/) — Dashboard, charts, and styles.
- [`backend/`](backend/) — Flask API, Open-Meteo client, model training, and evaluation.
- [`backend/tests/`](backend/tests/) — Forecast tests.
- [`.github/`](.github/) — Training and deployment workflow.
- [`vercel.json`](vercel.json) — Disables Vercel's direct Git builds.

## Course outline

The project includes an ML pipeline, model comparisons, and held-out evaluation. The course also requires a report and presentation. [Course PDF (local copy)](Project%20Instructions-%20PML%202026.pdf)
