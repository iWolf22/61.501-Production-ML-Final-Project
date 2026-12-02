import argparse
import csv
import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from open_meteo import (
    AIR_MODEL, AIR_UNITS, AIR_URL, ARCHIVE_URL, WEATHER_MODEL, WEATHER_UNITS, fetch, hourly,
)

OUTPUT = Path(__file__).resolve().parent / "evaluation" / "samples"
BEIJING = ZoneInfo("Asia/Shanghai")


def extract(start, end):
    dates = {"start_date": start.isoformat(), "end_date": end.isoformat()}
    raw = {
        "air": fetch(AIR_URL, AIR_UNITS, domains=AIR_MODEL, read_timeout=60, **dates),
        "weather": fetch(ARCHIVE_URL, WEATHER_UNITS, models=WEATHER_MODEL, read_timeout=60, **dates),
    }
    air = hourly(raw["air"], AIR_UNITS)
    weather = hourly(raw["weather"], WEATHER_UNITS)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = f"beijing_{start}_{end}"
    (OUTPUT / f"{stem}.json").write_text(json.dumps(raw, sort_keys=True), encoding="utf-8")
    table = OUTPUT / f"{stem}.csv"
    times = sorted(air.keys() | weather.keys())
    with table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("time_beijing", "time_epoch", *AIR_UNITS, *WEATHER_UNITS))
        for time in times:
            writer.writerow((
                datetime.fromtimestamp(time, BEIJING).isoformat(), time,
                *air.get(time, (None,) * len(AIR_UNITS)),
                *weather.get(time, (None,) * len(WEATHER_UNITS)),
            ))
    print(f"Saved {len(times)} hourly rows to {table}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download hourly Beijing air quality and weather data.")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2024, 1, 1), help="YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, default=date(2024, 1, 7), help="YYYY-MM-DD, inclusive")
    arguments = parser.parse_args()
    if arguments.end < arguments.start:
        parser.error("--end must not be before --start")
    extract(arguments.start, arguments.end)
