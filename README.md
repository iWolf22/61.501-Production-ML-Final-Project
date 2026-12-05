# Beijing Air

We built Beijing Air for 61.501 Production-Ready ML. It predicts how much PM2.5 will be in Beijing's air an hour from now.

[Live dashboard](https://61501-production-ml-web.vercel.app) · [Project proposal](https://docs.google.com/document/d/1DQeL0jUVjMA_TFPPnkxKO1UmRZT8N-ugtZEJNLRAv_Y/edit?tab=t.0) · [Meeting notes](https://docs.google.com/document/d/1S3jY2L8xw5lr3vwtZhwCw9BT7aaQTB6FH9gQ3BMYU7A/edit?tab=t.0) · [Course outline](#course-outline)

## How the forecast works

Random forest and linear regression use the same 16 inputs and predict the PM2.5 level:

- Six air pollution and six weather variables from the current hour.
- PM2.5 from 1, 3, and 24 hours ago, plus the average over the last 24 hours.

Gradient boosting uses 28 inputs and predicts the change from the current PM2.5: the 16 above, the one-hour change of each pollutant, and the Beijing hour of day and day of week.

The dashboard shows all three next-hour predictions. It also reruns the models for the past 24 completed hours and compares those predictions with CAMS PM2.5 estimates.

We train on Beijing air quality and weather data from January 2024 to August 2025, choose settings on September to November 2025, refit on both, and test on December 2025 to November 2026. Successful training runs include a copy of the data in the `evaluation` artifact. [Open-Meteo air quality](https://open-meteo.com/en/docs/air-quality-api) · [Open-Meteo weather archive](https://open-meteo.com/en/docs/historical-forecast-api) · [Training runs](https://github.com/iWolf22/61.501-Production-ML-Final-Project/actions/workflows/train-and-release.yml)

## Model development

- [`notebooks/eda_feature_engineering.ipynb`](notebooks/eda_feature_engineering.ipynb) — data exploration and dimensionality of the 35 candidate features.
- [`notebooks/model_training.ipynb`](notebooks/model_training.ipynb) — dimension reduction across the models in [`backend/experiments.py`](backend/experiments.py).
- [`notebooks/archive/`](notebooks/archive/) — earlier versions, kept for their saved results.

## Architecture

- The Next.js dashboard uses Material UI and Tailwind CSS. It sends one request to Flask for the forecast and the replay.
- Flask fetches hourly inputs from Open-Meteo and runs the three models through `POST /inference`.
- On pushes to `main`, GitHub Actions runs the checks, trains the models, and deploys Flask with the model bundle. Next.js deploys after Flask passes its checks. Both apps run on Vercel. [Workflow](.github/workflows/train-and-release.yml)

## Repository layout

- [`web/app/`](web/app/) — Dashboard, charts, and styles.
- [`backend/`](backend/) — Flask API, Open-Meteo client, model training, and evaluation.
- [`backend/tests/`](backend/tests/) — Forecast tests.
- [`.github/`](.github/) — Training and deployment workflow.
- [`vercel.json`](vercel.json) — Disables Vercel's direct Git builds.

## Course outline

The project includes an ML pipeline, model comparisons, and held-out evaluation. The course also requires a report and presentation. [Course PDF (local copy)](Project%20Instructions-%20PML%202026.pdf)
