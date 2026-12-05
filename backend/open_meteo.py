from datetime import UTC, datetime
from math import cos, isfinite, pi, sin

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
FEATURES = [*AIR_UNITS, *WEATHER_UNITS, "pm25_lag_1h", "pm25_lag_3h", "pm25_lag_24h", "pm25_mean_24h"]
# Weather forecast for the target hour. Wind is also given as east-west (u) and north-south (v) parts.
NEXT_WEATHER = (
    "temperature_2m", "surface_pressure", "dew_point_2m", "wind_u", "wind_v", "wind_speed_10m", "precipitation",
)
# Inputs of the boosted ensemble. Chosen with cross-validation in improve.py.
CHANGE_FEATURES = [
    *FEATURES, *(f"{name}_diff_1h" for name in AIR_UNITS),
    "hour_sin", "hour_cos", "hour_sin2", "hour_cos2", "dow_sin", "dow_cos",
    *(f"{name}_{kind}" for name in AIR_UNITS for kind in ("diff_3h", "diff_prev")),
    "pm25_share_of_pm10", "pm25_minus_mean_24h", "humidity_gap",
    *(f"{name}_next" for name in NEXT_WEATHER),
    "doy_sin", "doy_cos",
]
BEIJING_OFFSET = 8 * HOUR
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
    payload = fetch(WEATHER_URL, WEATHER_UNITS, models=WEATHER_MODEL, forecast_days=2, past_days=2)
    return hourly(payload, WEATHER_UNITS)


def pm25(row):
    value = row[0] if row else None
    return value if value is not None and isfinite(value) and value >= 0 else None


def features(air, weather, timestamp):
    current = (*air.get(timestamp, ()), *weather.get(timestamp, ()))
    history = [pm25(air.get(timestamp - offset * HOUR)) for offset in range(25)]
    if len(current) != 12 or any(v is None or not isfinite(v) for v in (*current, *history)):
        return None
    return [*current, history[1], history[3], history[24], sum(history[:24]) / 24]


def weather_values(row):
    """Named weather values for one hour, with None for anything missing."""
    values = dict(zip(WEATHER_UNITS, row or (None,) * len(WEATHER_UNITS)))
    values = {name: v if v is not None and isfinite(v) else None for name, v in values.items()}
    speed, direction = values["wind_speed_10m"], values["wind_direction_10m"]
    known = speed is not None and direction is not None
    values["wind_u"] = -speed * sin(direction * pi / 180) if known else None
    values["wind_v"] = -speed * cos(direction * pi / 180) if known else None
    return values


def change_features(air, weather, timestamp):
    base = features(air, weather, timestamp)
    earlier = [air.get(timestamp - offset * HOUR, ()) for offset in (1, 2, 3)]
    if base is None or any(len(row) != len(AIR_UNITS) or any(v is None or not isfinite(v) for v in row)
                           for row in earlier):
        return None
    current, (one, two, three) = air[timestamp], earlier
    now, following = weather_values(weather[timestamp]), weather_values(weather.get(timestamp + HOUR))
    local = datetime.fromtimestamp(timestamp + BEIJING_OFFSET, UTC)
    day, half_day, week = (2 * pi * local.hour / 24, 4 * pi * local.hour / 24, 2 * pi * local.weekday() / 7)
    year = 2 * pi * local.timetuple().tm_yday / 365.25
    pm = current[0]
    return [
        *base,
        *(value - before for value, before in zip(current, one)),
        sin(day), cos(day), sin(half_day), cos(half_day), sin(week), cos(week),
        *(change for value, first, second, third in zip(current, one, two, three)
          for change in (value - third, first - second)),
        pm / (current[1] + 1), pm - base[FEATURES.index("pm25_mean_24h")],
        now["temperature_2m"] - now["dew_point_2m"],
        # If the target hour's weather forecast is missing, the current value stands in.
        *(following[name] if following[name] is not None else now[name] for name in NEXT_WEATHER),
        sin(year), cos(year),
    ]
