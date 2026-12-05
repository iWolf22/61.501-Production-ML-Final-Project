from datetime import UTC, datetime
from math import cos, isfinite, pi, sin
from statistics import stdev

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HOUR = 3600
COORDINATES = {"latitude": 39.9042, "longitude": 116.4074}
AIR_MODEL = "cams_global"
WEATHER_MODEL = "cma_grapes_global"
AIR_UNITS = dict.fromkeys(
    ("pm2_5", "pm10", "sulphur_dioxide", "nitrogen_dioxide", "carbon_monoxide", "ozone"),
    "μg/m³",
)
WEATHER_UNITS = {
    "temperature_2m": "°C",
    "surface_pressure": "hPa",
    "dew_point_2m": "°C",
    "precipitation": "mm",
    "wind_direction_10m": "°",
    "wind_speed_10m": "km/h",
}
BASE_FEATURES = [*AIR_UNITS, *WEATHER_UNITS, "pm25_lag_1h", "pm25_lag_3h", "pm25_lag_24h", "pm25_mean_24h"]
FEATURES = [
    *BASE_FEATURES,
    *(f"{name}_diff_1h" for name in AIR_UNITS),
    "hour_sin", "hour_cos", "hour_sin2", "hour_cos2", "dow_sin", "dow_cos",
    "pm25_lag_2h", "pm25_lag_6h", "pm25_lag_12h", "pm25_mean_6h", "pm25_std_24h", "pm25_min_24h", "pm25_max_24h",
]
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
ARCHIVE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def hour_start(now=None):
    timestamp = int((now or datetime.now(UTC)).timestamp())
    return timestamp - timestamp % HOUR


def fetch(url, variables, *, read_timeout=12, **parameters):
    with requests.Session() as session:
        retry = Retry(total=1, backoff_factor=0.2, status_forcelist=(429, 500, 502, 503, 504),
                      respect_retry_after_header=False)
        session.mount("https://", HTTPAdapter(max_retries=retry))
        result = session.get(
            url,
            params={**COORDINATES, "timezone": "Asia/Shanghai", "timeformat": "unixtime",
                    "hourly": ",".join(variables), **parameters},
            timeout=(4, read_timeout),
        )
        result.raise_for_status()
        return result.json()


def hourly(payload, units):
    reported_units = payload.get("hourly_units", {})
    if any(reported_units.get(name) != unit for name, unit in units.items()):
        raise ValueError("Open-Meteo returned unexpected units or fields")
    values = payload["hourly"]
    times = values["time"]
    if len(set(times)) != len(times) or any(not isinstance(t, int) or t % HOUR for t in times):
        raise ValueError("Open-Meteo returned duplicate or invalid hourly timestamps")
    columns = [values[name] for name in units]
    if any(value is not None and not isinstance(value, (int, float)) for column in columns for value in column):
        raise ValueError("Open-Meteo returned non-numeric hourly values")
    return dict(zip(times, zip(*columns, strict=True), strict=True))


def recent_air():
    return hourly(fetch(AIR_URL, AIR_UNITS, domains=AIR_MODEL, past_days=3, forecast_days=1), AIR_UNITS)


def recent_weather():
    payload = fetch(WEATHER_URL, WEATHER_UNITS, models=WEATHER_MODEL, forecast_days=1, past_days=2)
    return hourly(payload, WEATHER_UNITS)


def pm25(row):
    value = row[0] if row else None
    return value if value is not None and isfinite(value) and value >= 0 else None


def features(air, weather, timestamp):
    """Model inputs for the hour at `timestamp`, in FEATURES order, or None if anything is missing."""
    current = (*air.get(timestamp, ()), *weather.get(timestamp, ()))
    previous = air.get(timestamp - HOUR, ())
    history = [pm25(air.get(timestamp - offset * HOUR)) for offset in range(25)]
    if (len(current) != 12 or len(previous) != 6
            or any(v is None or not isfinite(v) for v in (*current, *previous, *history))):
        return None
    day = history[:24]
    local = timestamp + 8 * HOUR  # Beijing has no daylight saving time
    hour = 2 * pi * (local // HOUR % 24) / 24
    weekday = 2 * pi * ((local // (24 * HOUR) + 3) % 7) / 7  # Monday is 0
    return [
        *current, history[1], history[3], history[24], sum(day) / 24,
        *(now - before for now, before in zip(current[:6], previous)),
        sin(hour), cos(hour), sin(2 * hour), cos(2 * hour), sin(weekday), cos(weekday),
        history[2], history[6], history[12], sum(history[:6]) / 6, stdev(day), min(day), max(day),
    ]
