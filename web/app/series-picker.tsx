"use client";

import { Button, Chip } from "@mui/material";
import { useState } from "react";
import { MODELS } from "./forecast";

type Option = { id: string; name: string; color: string };

// Six lines at once are hard to read, so charts start with a few and let the reader choose.
const DEFAULT = ["boosted_ensemble", "lightgbm", "random_forest"];

export function useSeries(reference?: Option) {
  const options: readonly Option[] = reference ? [reference, ...MODELS] : MODELS;
  const [shown, setShown] = useState<string[]>(reference ? [reference.id, ...DEFAULT] : DEFAULT);
  const picker = (
    <div className="series-picker flex flex-wrap items-center gap-2" role="group" aria-label="Lines shown in the chart">
      {options.map(({ id, name, color }) => {
        const on = shown.includes(id);
        return <Chip key={id} label={name} size="small" variant={on ? "filled" : "outlined"} aria-pressed={on}
          icon={<i aria-hidden="true" style={{ background: on ? color : "transparent", border: `2px solid ${color}` }} />}
          onClick={() => setShown((now) => on ? now.filter((other) => other !== id) : [...now, id])} />;
      })}
      <Button size="small" onClick={() => setShown(options.map(({ id }) => id))}>All</Button>
      <Button size="small" onClick={() => setShown(reference ? [reference.id] : [])}>Clear</Button>
    </div>
  );
  return { shown: (id: string) => shown.includes(id), picker };
}
