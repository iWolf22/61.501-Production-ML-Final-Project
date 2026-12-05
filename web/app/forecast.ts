export const MODELS = [
  { id: "random_forest", name: "Random forest", color: "#008a73" },
  { id: "linear_regression", name: "Linear regression", color: "#7352a3" },
  { id: "boosted_ensemble", name: "Boosted ensemble", color: "#b4541e" },
  { id: "gradient_boosting", name: "Gradient boosting", color: "#2a6fdb" },
  { id: "tuned_random_forest", name: "Tuned random forest", color: "#c2467a" },
  { id: "lightgbm", name: "LightGBM", color: "#7d7a00" },
] as const;

type ModelId = (typeof MODELS)[number]["id"];

export type Prediction = {
  target_time: string;
  predicted_pm25: number | null;
  input_pm25: number | null;
  reference_pm25: number | null;
};

export type Predictions = Record<ModelId, Prediction[]>;

type Scores = { mae: number; rmse: number };

export type HeldOut = { start: string; end: string; models: Record<ModelId | "persistence", Scores> };

export function mostAccurate(heldOut: HeldOut) {
  return MODELS.reduce((best, model) => heldOut.models[model.id].mae < heldOut.models[best.id].mae ? model : best).id;
}

export const value = (number: number | null | undefined) => number?.toFixed(1) ?? "—";
export const UNIT = "µg/m³";
export const HOUR_MS = 3_600_000;
export const clock = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Shanghai", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
export const dateTime = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Shanghai", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});

export function absoluteError(row: Prediction) {
  return row.predicted_pm25 === null || row.reference_pm25 === null
    ? null : Math.abs(row.predicted_pm25 - row.reference_pm25);
}

export function score(rows: Prediction[]) {
  const errors = rows.map(absoluteError).filter((error) => error !== null);
  const count = errors.length;
  return {
    count,
    mae: count ? errors.reduce((sum, error) => sum + error, 0) / count : null,
    rmse: count ? Math.sqrt(errors.reduce((sum, error) => sum + error ** 2, 0) / count) : null,
  };
}
