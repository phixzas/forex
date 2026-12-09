import pandas as pd
import requests


OANDA_PRACTICE_URL = "https://api-fxpractice.oanda.com"
MAX_CANDLES_PER_REQUEST = 5000
CANDLE_INTERVAL = pd.Timedelta(minutes=5)


class OandaDataError(Exception):
    pass


def _format_timestamp(value):
    return value.isoformat().replace("+00:00", "Z")


def validate_history_coverage(data, start, end, tolerance_days=7):
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    tolerance = pd.Timedelta(days=tolerance_days)
    if data.index.min() > start + tolerance:
        raise OandaDataError(
            f"OANDA history starts at {data.index.min():%Y-%m-%d}, later than "
            f"the requested start {start:%Y-%m-%d}; five years are not available."
        )
    if data.index.max() < end - tolerance:
        raise OandaDataError(
            f"OANDA history ends at {data.index.max():%Y-%m-%d}, earlier than "
            f"the requested end {end:%Y-%m-%d}; recent history is incomplete."
        )


def fetch_oanda_candles(instrument, token, start, end):
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("OANDA candle timestamps must include a timezone.")
    if start >= end:
        raise ValueError("The OANDA candle start time must be before the end time.")

    url = f"{OANDA_PRACTICE_URL}/v3/instruments/{instrument}/candles"
    headers = {"Authorization": f"Bearer {token}"}
    cursor = start
    candles_by_time = {}

    with requests.Session() as session:
        while cursor < end:
            response = session.get(
                url,
                headers=headers,
                params={
                    "granularity": "M5",
                    "price": "M",
                    "from": _format_timestamp(cursor),
                    "count": MAX_CANDLES_PER_REQUEST,
                },
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
            candles = payload.get("candles") if isinstance(payload, dict) else None
            if not isinstance(candles, list):
                raise OandaDataError("OANDA returned an invalid candles response.")
            if not candles:
                break

            for candle in candles:
                if not isinstance(candle, dict) or "time" not in candle:
                    raise OandaDataError("OANDA returned a malformed candle.")
                if not candle.get("complete", False):
                    continue
                midpoint = candle.get("mid")
                if (
                    not isinstance(midpoint, dict)
                    or not {"o", "h", "l", "c"}.issubset(midpoint)
                    or "volume" not in candle
                ):
                    raise OandaDataError(
                        "OANDA returned a completed candle with incomplete data."
                    )
                timestamp = pd.to_datetime(candle["time"], utc=True)
                if timestamp >= end:
                    continue
                candles_by_time[timestamp] = {
                    "Open": midpoint["o"],
                    "High": midpoint["h"],
                    "Low": midpoint["l"],
                    "Close": midpoint["c"],
                    "Volume": candle["volume"],
                }

            if len(candles) < MAX_CANDLES_PER_REQUEST:
                break

            last_timestamp = pd.to_datetime(candles[-1]["time"], utc=True)
            if last_timestamp >= end:
                break
            next_cursor = last_timestamp + CANDLE_INTERVAL
            if next_cursor <= cursor:
                raise OandaDataError("OANDA candle pagination did not advance.")
            cursor = next_cursor

    if not candles_by_time:
        raise OandaDataError(
            f"OANDA returned no completed candles for {instrument} in the requested range."
        )

    data = pd.DataFrame.from_dict(candles_by_time, orient="index")
    data.index.name = "Datetime"
    data = data.sort_index()
    data[["Open", "High", "Low", "Close", "Volume"]] = data[
        ["Open", "High", "Low", "Close", "Volume"]
    ].apply(pd.to_numeric)
    return data
