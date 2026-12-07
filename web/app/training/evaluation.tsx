"use client";

import { IconButton, Popover, Table, TableBody, TableCell, TableContainer, TableHead, TableRow } from "@mui/material";
import { BarChart } from "@mui/x-charts/BarChart";
import { LineChart } from "@mui/x-charts/LineChart";
import { useId, useState, type ReactNode } from "react";
import { MODELS, UNIT, value, type HeldOut } from "../forecast";
import { useSeries } from "../series-picker";

type Id = keyof HeldOut["models"];
type Errors = Record<Id, number>;

type Detection = { recall: number; precision: number | null; f1: number | null };

export type Report = {
  model_id: string;
  seed: number;
  split_rows: { train: number; validation: number; refit: number; test: number };
  split_boundaries_utc: [string, string, string, string];
  data_coverage: { expected_hours: number; air_hours: number; weather_hours: number; complete_hours: number };
  trials: { model: Id; parameters: { max_depth?: number }; validation: { mae: number; rmse: number } }[];
  test: Record<Id, { mae: number; rmse: number }>;
  persistence: { validation: { mae: number; rmse: number }; test: { mae: number; rmse: number } };
  evaluation: {
    by_month: { month: string; hours: number; mae: Errors }[];
    by_level: { level: string; hours: number; mae: Errors }[];
    spike_hours: number;
    spikes: Record<Id, Detection>;
    high_hours: number;
    high: Record<Id, Detection>;
  };
  research: {
    reduction: { models: string[]; rows: { method: string; mae: number[] }[] };
    steps: { step: string; mae: number }[];
    fewer: { method: string; inputs: number; boosting: number; ensemble: number }[];
    mixes: { method: string; mae: number; weights: Record<string, number> | null }[];
  };
};

const SERIES = [...MODELS, { id: "persistence", name: "No change", color: "#8a9a95" } as const];
const NAMES = Object.fromEntries(SERIES.map(({ id, name }) => [id, name])) as Record<Id, string>;
const day = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Shanghai", day: "numeric", month: "short", year: "numeric" });
const month = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", month: "short", year: "2-digit" });
const count = (number: number) => number.toLocaleString("en-GB");
const percent = (share: number | null) => share === null ? "—" : `${Math.round(100 * share)}%`;
const error = (measurement: number | null) => measurement === null ? "—" : `${value(measurement)} MAE (${UNIT})`;

function Section({ title, note, children }: { title: string; note: string; children: React.ReactNode }) {
  return (
    <section className="history-card" aria-label={title}>
      <div className="history-heading"><h2>{title}</h2><p>{note}</p></div>
      {children}
    </section>
  );
}

function Data({ label, head, rows }: { label: string; head: ReactNode[]; rows: (string | number)[][] }) {
  return (
    <TableContainer className="history-table">
      <Table size="small" aria-label={label}>
        <TableHead>
          <TableRow>{head.map((heading, i) => <TableCell key={i} align={i ? "right" : "left"}>{heading}</TableCell>)}</TableRow>
        </TableHead>
        <TableBody>
          {rows.map((row) => (
            <TableRow key={row.join("|")}>
              {row.map((cell, i) => i
                ? <TableCell key={i} align="right">{cell}</TableCell>
                : <TableCell key={i} component="th" scope="row">{cell}</TableCell>)}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </TableContainer>
  );
}

function EventInfo({ label, equation, event, caughtDefinition, total, definition }: {
  label: string; equation: string; event: string; caughtDefinition: string; total: string; definition: string;
}) {
  const id = useId();
  const [anchor, setAnchor] = useState<HTMLButtonElement | null>(null);
  return (
    <>
      {label}{" "}
      <IconButton size="small" color="primary" aria-label={`About ${label.toLowerCase()}`}
        aria-haspopup="dialog" aria-expanded={Boolean(anchor)} aria-controls={anchor ? id : undefined}
        onClick={(event) => setAnchor(event.currentTarget)}>
        <span aria-hidden="true">ⓘ</span>
      </IconButton>
      <Popover open={Boolean(anchor)} anchorEl={anchor} onClose={() => setAnchor(null)}
        anchorOrigin={{ vertical: "bottom", horizontal: "right" }}
        transformOrigin={{ vertical: "top", horizontal: "right" }}
        slotProps={{ paper: {
          id, role: "dialog", "aria-label": label, "aria-modal": true,
          sx: { maxWidth: "min(24rem, calc(100vw - 32px))", p: 2, fontSize: "0.875rem" },
        } }}>
        <strong>{equation}</strong>
        <dl className="mt-3">
          <dt className="font-semibold">Caught {event}</dt>
          <dd>{caughtDefinition}</dd>
          <dt className="mt-2 font-semibold">{total}</dt>
          <dd>{definition}</dd>
        </dl>
      </Popover>
    </>
  );
}

function Events({ label, models, scores, kind }: {
  label: string; models: readonly { id: Id; name: string }[]; scores: Record<Id, Detection>; kind: "rise" | "high";
}) {
  const event = kind === "rise" ? "rise" : "high-pollution hour";
  const threshold = kind === "rise" ? `rises by at least 15 ${UNIT}` : `is at least 75 ${UNIT}`;
  const caughtDefinition = kind === "rise"
    ? `Both actual and predicted PM2.5 rise by at least 15 ${UNIT} from the same starting hour.`
    : `Both actual and predicted PM2.5 are at least 75 ${UNIT} for the same target hour.`;
  return <Data label={label} head={["Model", "F1",
    <EventInfo label="Events caught" equation={`Recall = caught ${event}s ÷ all actual ${event}s`}
      event={event} caughtDefinition={caughtDefinition} total={`All actual ${event}s`}
      definition={`Every test hour when actual PM2.5 ${threshold}.`} />,
    <EventInfo label="Warnings that were right" equation={`Precision = caught ${event}s ÷ all predicted ${event}s`}
      event={event} caughtDefinition={caughtDefinition} total={`All predicted ${event}s`}
      definition={`Every test hour when predicted PM2.5 ${threshold}.`} />,
  ]}
    rows={models.map(({ id, name }) => [
      name, scores[id].f1?.toFixed(2) ?? "—", percent(scores[id].recall), percent(scores[id].precision)])} />;
}

export function Evaluation({ report }: { report: Report }) {
  const { split_rows: rows, split_boundaries_utc: edges, data_coverage: coverage, evaluation, research } = report;
  const reference = SERIES[SERIES.length - 1];
  const byMonth = useSeries(reference);
  const byLevel = useSeries(reference);
  const period = (from: string, to: string) =>
    `${day.format(new Date(from))} to ${day.format(new Date(new Date(to).getTime() - 1))}`;
  const monthRows = evaluation.by_month.map((row) => ({ label: month.format(new Date(`${row.month}-01T00:00:00Z`)), ...row }));
  const series = (data: { mae: Errors }[], shown: (id: string) => boolean) => SERIES.filter(({ id }) => shown(id)).map(({ id, name, color }) => ({
    id, label: name, color, data: data.map((row) => row.mae[id]), valueFormatter: error,
  }));

  return (
    <>
      <Section title="Training run" note={`Model version ${report.model_id} · random seed ${report.seed}`}>
        <div className="metric-grid grid sm:grid-cols-4">
          {([["Hours requested", coverage.expected_hours], ["With air readings", coverage.air_hours],
            ["With weather", coverage.weather_hours], ["Complete", coverage.complete_hours]] as const).map(([label, number]) => (
            <div key={label}><span>{label}</span><strong>{count(number)}</strong></div>
          ))}
        </div>
        <Data label="Data splits" head={["Split", "Period (Beijing)", "Examples"]} rows={[
          ["Train", period(edges[0], edges[1]), count(rows.train)],
          ["Validation (settings chosen)", period(edges[1], edges[2]), count(rows.validation)],
          ["Refit before testing", period(edges[0], edges[2]), count(rows.refit)],
          ["Held-out test", period(edges[2], edges[3]), count(rows.test)],
        ]} />
      </Section>

      <Section title="Validation" note="Every candidate trained by this run, scored on the validation split.">
        <Data label="Validation errors" head={["Candidate", `MAE (${UNIT})`, `RMSE (${UNIT})`]} rows={[
          ...report.trials.map(({ model, parameters, validation }) => [
            `${NAMES[model]}${parameters.max_depth ? `, depth ${parameters.max_depth}` : ""}`,
            value(validation.mae), value(validation.rmse)]),
          [NAMES.persistence, value(report.persistence.validation.mae), value(report.persistence.validation.rmse)],
        ]} />
      </Section>

      <Section title="Held-out error by month" note="Mean absolute error. Lower is better.">
        {byMonth.picker}
        <LineChart height={300} skipAnimation grid={{ horizontal: true }}
          series={series(monthRows, byMonth.shown).map((line) => ({ ...line, curve: "linear" as const }))}
          xAxis={[{ scaleType: "point", data: monthRows.map((row) => row.label), label: "Months" }]}
          yAxis={[{ min: 0, width: 55, label: "MAE" }]}
          desc="Monthly mean absolute error of each model on the held-out year." />
        <details>
          <summary className="table-button">Show monthly values</summary>
          <Data label="Error by month" head={["Month", "Hours", ...SERIES.map(({ name }) => name)]}
            rows={monthRows.map((row) => [row.label, count(row.hours), ...SERIES.map(({ id }) => value(row.mae[id]))])} />
        </details>
      </Section>

      <Section title="Held-out error by pollution level" note={`Grouped by the actual PM2.5 in ${UNIT}.`}>
        {byLevel.picker}
        <BarChart height={300} skipAnimation grid={{ horizontal: true }} borderRadius={4}
          series={series(evaluation.by_level, byLevel.shown)}
          xAxis={[{ scaleType: "band", data: evaluation.by_level.map((row) => row.level), label: `PM2.5 level (${UNIT})` }]}
          yAxis={[{ min: 0, width: 55, label: "MAE" }]}
          desc="Mean absolute error of each model by actual pollution level." />
        <Data label="Error by pollution level" head={["PM2.5 level", "Hours", ...SERIES.map(({ name }) => name)]}
          rows={evaluation.by_level.map((row) => [row.level, count(row.hours), ...SERIES.map(({ id }) => value(row.mae[id]))])} />
      </Section>

      <Section title="Sharp rises"
        note={`${count(evaluation.spike_hours)} held-out hours rose by 15 ${UNIT} or more. F1 balances rises caught against false warnings; 1 is best.`}>
        <Events label="Detection of sharp rises" models={MODELS} scores={evaluation.spikes} kind="rise" />
      </Section>

      <Section title="High-pollution hours"
        note={`${count(evaluation.high_hours)} held-out hours reached 75 ${UNIT} or more.`}>
        <Events label="Detection of high-pollution hours" models={SERIES} scores={evaluation.high} kind="high" />
      </Section>

      <Section title="How the boosted ensemble improved" note="Cross-validated MAE on 2025 folds, from backend/improve.py.">
        <Data label="Improvement steps" head={["Step", `MAE (${UNIT})`]}
          rows={research.steps.map(({ step, mae }) => [step, mae.toFixed(2)])} />
      </Section>

      <Section title="Does dropping inputs help the ensemble?"
        note="No: the best reduced sets differ from all 52 inputs by less than 0.5%. Cross-validated MAE.">
        <Data label="Reducing the 52 inputs" head={["Inputs kept", "Count", "Gradient boosting", "Ensemble"]}
          rows={research.fewer.map(({ method, inputs, boosting, ensemble }) => [
            method, inputs, boosting.toFixed(2), ensemble.toFixed(2)])} />
      </Section>

      <Section title="Mixing the models"
        note="Weights are learned from earlier folds and scored on later ones (2 to 5), so these differ from the table above.">
        <Data label="Model mixing" head={["Mix", `MAE (${UNIT})`, "Share given to linear regression"]}
          rows={research.mixes.map(({ method, mae, weights }) => [
            method, mae.toFixed(2), weights?.["linear regression"] === undefined ? "—" : weights["linear regression"].toFixed(2)])} />
      </Section>

      <Section title="Dropping inputs and PCA"
        note="Cross-validated MAE from notebooks/model_training.ipynb. PCA was rejected: it raised the error of every model.">
        <Data label="Dimension reduction errors" head={["Inputs", ...research.reduction.models]}
          rows={research.reduction.rows.map(({ method, mae }) => [method, ...mae.map((number) => number.toFixed(2))])} />
      </Section>
    </>
  );
}
