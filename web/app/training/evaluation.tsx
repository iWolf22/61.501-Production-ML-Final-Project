"use client";

import { Table, TableBody, TableCell, TableContainer, TableHead, TableRow } from "@mui/material";
import { BarChart } from "@mui/x-charts/BarChart";
import { LineChart } from "@mui/x-charts/LineChart";
import { MODELS, UNIT, value, type HeldOut } from "../forecast";

type Id = keyof HeldOut["models"];
type Errors = Record<Id, number>;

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
    spikes: Record<Id, { recall: number; precision: number | null }>;
  };
  research: {
    reduction: { models: string[]; rows: { method: string; mae: number[] }[] };
    steps: { step: string; mae: number }[];
  };
};

const SERIES = [...MODELS, { id: "persistence", name: "No change", color: "#8a9a95" } as const];
const NAMES = Object.fromEntries(SERIES.map(({ id, name }) => [id, name])) as Record<Id, string>;
const day = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Shanghai", day: "numeric", month: "short", year: "numeric" });
const month = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", month: "short", year: "2-digit" });
const count = (number: number) => number.toLocaleString("en-GB");
const percent = (share: number | null) => share === null ? "—" : `${Math.round(100 * share)}%`;
const error = (measurement: number | null) => measurement === null ? "—" : `${value(measurement)} ${UNIT}`;

function Section({ title, note, children }: { title: string; note: string; children: React.ReactNode }) {
  return (
    <section className="history-card" aria-label={title}>
      <div className="history-heading"><h2>{title}</h2><p>{note}</p></div>
      {children}
    </section>
  );
}

function Data({ label, head, rows }: { label: string; head: string[]; rows: (string | number)[][] }) {
  return (
    <TableContainer className="history-table">
      <Table size="small" aria-label={label}>
        <TableHead>
          <TableRow>{head.map((text, i) => <TableCell key={text} align={i ? "right" : "left"}>{text}</TableCell>)}</TableRow>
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

export function Evaluation({ report }: { report: Report }) {
  const { split_rows: rows, split_boundaries_utc: edges, data_coverage: coverage, evaluation, research } = report;
  const period = (from: string, to: string) =>
    `${day.format(new Date(from))} to ${day.format(new Date(new Date(to).getTime() - 1))}`;
  const monthRows = evaluation.by_month.map((row) => ({ label: month.format(new Date(`${row.month}-01T00:00:00Z`)), ...row }));
  const series = (data: { mae: Errors }[]) => SERIES.map(({ id, name, color }) => ({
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
        <LineChart height={300} skipAnimation grid={{ horizontal: true }}
          series={series(monthRows).map((line) => ({ ...line, curve: "linear" as const }))}
          xAxis={[{ scaleType: "point", data: monthRows.map((row) => row.label) }]} yAxis={[{ min: 0, width: 40 }]}
          desc="Monthly mean absolute error of each model on the held-out year." />
        <details>
          <summary className="table-button">Show monthly values</summary>
          <Data label="Error by month" head={["Month", "Hours", ...SERIES.map(({ name }) => name)]}
            rows={monthRows.map((row) => [row.label, count(row.hours), ...SERIES.map(({ id }) => value(row.mae[id]))])} />
        </details>
      </Section>

      <Section title="Held-out error by pollution level" note={`Grouped by the actual PM2.5 in ${UNIT}.`}>
        <BarChart height={300} skipAnimation grid={{ horizontal: true }} borderRadius={4}
          series={series(evaluation.by_level)}
          xAxis={[{ scaleType: "band", data: evaluation.by_level.map((row) => row.level) }]} yAxis={[{ min: 0, width: 40 }]}
          desc="Mean absolute error of each model by actual pollution level." />
        <Data label="Error by pollution level" head={["PM2.5 level", "Hours", ...SERIES.map(({ name }) => name)]}
          rows={evaluation.by_level.map((row) => [row.level, count(row.hours), ...SERIES.map(({ id }) => value(row.mae[id]))])} />
      </Section>

      <Section title="Sharp rises" note={`${count(evaluation.spike_hours)} held-out hours rose by 15 ${UNIT} or more.`}>
        <Data label="Detection of sharp rises" head={["Model", "Rises caught", "Warnings that were right"]}
          rows={MODELS.map(({ id, name }) => [name, percent(evaluation.spikes[id].recall), percent(evaluation.spikes[id].precision)])} />
      </Section>

      <Section title="How the third model improved" note="Cross-validated MAE on 2025 folds, from backend/improve.py.">
        <Data label="Improvement steps" head={["Step", `MAE (${UNIT})`]}
          rows={research.steps.map(({ step, mae }) => [step, mae.toFixed(2)])} />
      </Section>

      <Section title="Dropping inputs and PCA"
        note="Cross-validated MAE from notebooks/model_training.ipynb. PCA was rejected: it raised the error of every model.">
        <Data label="Dimension reduction errors" head={["Inputs", ...research.reduction.models]}
          rows={research.reduction.rows.map(({ method, mae }) => [method, ...mae.map((number) => number.toFixed(2))])} />
      </Section>
    </>
  );
}
