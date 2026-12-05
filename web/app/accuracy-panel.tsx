"use client";

import { Table, TableBody, TableCell, TableContainer, TableHead, TableRow } from "@mui/material";
import { MODELS, UNIT, value, type HeldOut } from "./forecast";

const month = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Shanghai", month: "short", year: "numeric" });

export function AccuracyPanel({ heldOut }: { heldOut: HeldOut }) {
  const rows = [...MODELS, { id: "persistence", name: "No change from the current hour" } as const]
    .map(({ id, name }) => ({ id, name, ...heldOut.models[id] }))
    .sort((a, b) => a.mae - b.mae);
  const baseline = heldOut.models.persistence.mae;
  // The end boundary is exclusive, so step back one hour to name the last month.
  const last = new Date(new Date(heldOut.end).getTime() - 1);

  return (
    <section className="history-card" aria-labelledby="held-out-accuracy">
      <div className="history-heading">
        <h2 id="held-out-accuracy">Accuracy on a held-out year</h2>
        <p>{month.format(new Date(heldOut.start))} to {month.format(last)}, one hour ahead. Lower errors are better.</p>
      </div>
      <TableContainer>
        <Table size="small" aria-label={`Held-out errors in ${UNIT}`}>
          <TableHead>
            <TableRow>
              <TableCell>Model</TableCell>
              <TableCell align="right">MAE ({UNIT})</TableCell>
              <TableCell align="right">RMSE ({UNIT})</TableCell>
              <TableCell align="right">MAE below no change</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {rows.map(({ id, name, mae, rmse }) => (
              <TableRow key={id}>
                <TableCell component="th" scope="row">{name}</TableCell>
                <TableCell align="right">{value(mae)}</TableCell>
                <TableCell align="right">{value(rmse)}</TableCell>
                <TableCell align="right">{id === "persistence" ? "—" : `${Math.round(100 * (1 - mae / baseline))}%`}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </TableContainer>
    </section>
  );
}
