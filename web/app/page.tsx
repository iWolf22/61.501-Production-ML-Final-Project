import { Chip } from "@mui/material";
import { AccuracyPanel } from "./accuracy-panel";
import { HistoryPanel } from "./history-panel";
import { RefreshButton } from "./refresh-button";
import { dateTime, HOUR_MS, MODELS, mostAccurate, score, UNIT, value, type HeldOut, type Predictions } from "./forecast";

export const dynamic = "force-dynamic";
export const maxDuration = 60;
const REPLAY_HOURS = 24;

async function infer(dates: string[]): Promise<{ predictions: Predictions; heldOut?: HeldOut } | null> {
  const url = process.env.FLASK_API_URL;
  if (!url) return null;
  const headers = new Headers({ "Content-Type": "application/json" });
  const bypass = process.env.FLASK_PROTECTION_BYPASS;
  if (bypass) headers.set("x-vercel-protection-bypass", bypass);
  try {
    const response = await fetch(new URL("/inference", url), {
      method: "POST",
      headers,
      body: JSON.stringify({ dates, models: MODELS.map(({ id }) => id) }),
      cache: "no-store",
      signal: AbortSignal.timeout(40_000),
    });
    if (!response.ok) return null;
    const { predictions, held_out: heldOut } = await response.json();
    return MODELS.every(({ id }) => predictions?.[id]?.length === dates.length) ? { predictions, heldOut } : null;
  } catch {
    return null;
  }
}

export default async function Page() {
  const hour = Math.floor(Date.now() / HOUR_MS) * HOUR_MS;
  const target = new Date(hour + HOUR_MS);
  const historyDates = Array.from({ length: REPLAY_HOURS },
    (_, index) => new Date(hour - (REPLAY_HOURS - index) * HOUR_MS).toISOString());
  const result = await infer([...historyDates, target.toISOString()]);
  const predictions = result?.predictions;
  const heldOut = result?.heldOut?.models ? result.heldOut : undefined;
  const best = heldOut && mostAccurate(heldOut);
  const history = predictions && Object.fromEntries(
    MODELS.map(({ id }) => [id, predictions[id].slice(0, REPLAY_HOURS)]),
  ) as Predictions;

  return (
    <>
      <header className="site-header">
        <div className="shell flex items-center justify-between gap-4">
          <span className="wordmark"><i aria-hidden="true"><b /><b /><b /></i>Beijing Air</span>
          <RefreshButton />
        </div>
      </header>
      <main className="shell">
        <div className="intro flex flex-wrap items-end justify-between gap-3">
          <div>
            <h1>Beijing air quality</h1>
            <p>Next-hour PM2.5 forecasts and a 24-hour replay.</p>
          </div>
          <span className="location">Beijing, China · UTC+8</span>
        </div>
        <section className="hero" aria-labelledby="next-forecast">
          <div>
            <h2 id="next-forecast">Next-hour forecast</h2>
            <p className="target">{dateTime.format(target)} Beijing time</p>
          </div>
          <div className="grid gap-3 sm:grid-cols-3">
            {MODELS.map(({ id, name }) => {
              const row = predictions?.[id][REPLAY_HOURS];
              const estimate = row?.predicted_pm25 ?? null;
              const input = row?.input_pm25 ?? null;
              return (
                <div className="forecast-card" key={id}>
                  <h3>{name}</h3>
                  {id === best && <Chip className="best" size="small" variant="outlined" label="Most accurate on held-out year" />}
                  {estimate === null ? <p className="forecast-unavailable">Unavailable</p> : (
                    <div className="forecast-value flex flex-wrap items-baseline gap-x-2">
                      <strong>{value(estimate)}</strong><span>{UNIT}</span>
                    </div>
                  )}
                  {estimate !== null && input !== null && estimate - input >= 15 && (
                    <Chip className="spike" size="small" label="Spike forecast" />
                  )}
                </div>
              );
            })}
          </div>
          <p className="issue-time">
            {predictions ? `Current-hour CAMS PM2.5: ${value(predictions.random_forest[REPLAY_HOURS].input_pm25)} ${UNIT}`
              : "The forecast service is temporarily unavailable."}
          </p>
        </section>
        <section className="history-card" aria-labelledby="forecast-history">
          <div className="history-heading">
            <h2 id="forecast-history">24-hour retrospective replay</h2>
            <p>Recomputed forecasts compared with CAMS PM2.5 at each completed hour.</p>
          </div>
          {history ? (
            <>
              <div className="metric-grid grid gap-3 sm:grid-cols-3">
                {MODELS.map(({ id, name, color }) => {
                  const { mae, rmse, count } = score(history[id]);
                  return (
                    <div key={id}>
                      <strong className="model-label" style={{ color }}>{name}</strong>
                      <span>MAE {value(mae)} · RMSE {value(rmse)} {UNIT}</span>
                      <span>{`${count} of ${REPLAY_HOURS} hours scored`}</span>
                    </div>
                  );
                })}
              </div>
              <HistoryPanel predictions={history} />
            </>
          ) : <p className="empty-chart" role="status">Replay is temporarily unavailable.</p>}
        </section>
        {heldOut && <AccuracyPanel heldOut={heldOut} />}
        <footer className="site-footer flex flex-wrap justify-between gap-3">
          <span>CAMS PM2.5 values are regional model estimates.</span>
          <span>Data from <a href="https://open-meteo.com/">Open-Meteo</a> and <a href="https://atmosphere.copernicus.eu/">Copernicus CAMS</a></span>
        </footer>
      </main>
    </>
  );
}
