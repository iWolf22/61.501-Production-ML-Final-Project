"use client";

import { Table, TableBody, TableCell, TableContainer, TableHead, TableRow } from "@mui/material";
import { LineChart } from "@mui/x-charts/LineChart";
import { absoluteError, clock, dateTime, MODELS, UNIT, value, type Predictions } from "./forecast";
import { useSeries } from "./series-picker";

export function HistoryPanel({ predictions }: { predictions: Predictions }) {
  const { shown, picker } = useSeries({ id: "reference", name: "CAMS reference", color: "#627671" });
  const rows = predictions.random_forest;
  const times = rows.map(({ target_time }) => target_time);
  const series = [
    ...(shown("reference") ? [{ label: "CAMS reference", color: "#627671", data: rows.map((row) => row.reference_pm25) }] : []),
    ...MODELS.filter(({ id }) => shown(id)).map(({ id, name, color }) => ({
      label: name, color, data: predictions[id].map((row) => row.predicted_pm25),
    })),
  ];

  if (rows.every((row) => row.reference_pm25 === null && row.predicted_pm25 === null)) {
    return <p className="empty-chart" role="status">Hourly data is temporarily unavailable.</p>;
  }

  return (
    <>
      {picker}
      <LineChart
        series={series.map((line) => ({
          ...line, valueFormatter: (measurement) => measurement === null ? "—" : `${value(measurement)} ${UNIT}`,
        }))}
        xAxis={[{
          scaleType: "point",
          data: times,
          tickInterval: times.filter((_, index) => index % 4 === 0),
          valueFormatter: (time, context) => (context.location === "tick" ? clock : dateTime).format(new Date(time)),
        }]}
        yAxis={[{ min: 0, width: 46 }]}
        height={280}
        grid={{ horizontal: true }}
        skipAnimation
        desc="Hourly comparison of the selected models and the CAMS reference."
      />
      <details>
        <summary className="table-button">Show hourly values and errors</summary>
        <TableContainer className="history-table">
          <Table size="small" aria-label="Hourly forecast errors in micrograms per cubic metre">
            <TableHead>
              <TableRow>
                <TableCell>Beijing time</TableCell>
                <TableCell align="right">CAMS reference</TableCell>
                {MODELS.map(({ id, name }) => <TableCell key={id} align="right">{name} (error)</TableCell>)}
              </TableRow>
            </TableHead>
            <TableBody>
              {rows.map((row, index) => (
                <TableRow key={row.target_time}>
                  <TableCell component="th" scope="row">{dateTime.format(new Date(row.target_time))}</TableCell>
                  <TableCell align="right">{value(row.reference_pm25)}</TableCell>
                  {MODELS.map(({ id }) => {
                    const prediction = predictions[id][index];
                    return <TableCell key={id} align="right">
                      {value(prediction.predicted_pm25)} ({value(absoluteError(prediction))})
                    </TableCell>;
                  })}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </TableContainer>
      </details>
    </>
  );
}
