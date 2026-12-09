import unittest
from unittest.mock import Mock, patch

import pandas as pd

from oanda_data import (
    MAX_CANDLES_PER_REQUEST,
    OandaDataError,
    fetch_oanda_candles,
    validate_history_coverage,
)


def make_candle(timestamp, complete=True, close="1.10000"):
    return {
        "time": timestamp,
        "complete": complete,
        "volume": 12,
        "mid": {
            "o": "1.09900",
            "h": "1.10100",
            "l": "1.09800",
            "c": close,
        },
    }


class FetchOandaCandlesTests(unittest.TestCase):
    @patch("oanda_data.requests.Session")
    def test_returns_completed_midpoint_candles(self, session_class):
        response = Mock()
        response.json.return_value = {
            "candles": [
                make_candle("2026-12-09T12:00:00Z"),
                make_candle("2026-12-09T12:05:00Z", complete=False),
            ]
        }
        session = session_class.return_value.__enter__.return_value
        session.get.return_value = response

        data = fetch_oanda_candles(
            "EUR_USD",
            "test-token",
            pd.Timestamp("2026-12-09T12:00:00Z"),
            pd.Timestamp("2026-12-09T12:10:00Z"),
        )

        self.assertEqual(len(data), 1)
        self.assertEqual(data.iloc[0]["Close"], 1.1)
        self.assertEqual(data.iloc[0]["Volume"], 12)
        session.get.assert_called_once()

    @patch("oanda_data.requests.Session")
    def test_paginates_without_repeating_the_last_candle(self, session_class):
        first_page = [
            make_candle(
                (pd.Timestamp("2026-01-01T00:00:00Z") + pd.Timedelta(minutes=5 * i))
                .isoformat()
                .replace("+00:00", "Z")
            )
            for i in range(MAX_CANDLES_PER_REQUEST)
        ]
        last_timestamp = pd.Timestamp(first_page[-1]["time"])
        second_page = [
            make_candle(
                (last_timestamp + pd.Timedelta(minutes=5)).isoformat().replace(
                    "+00:00", "Z"
                )
            )
        ]
        responses = [Mock(), Mock()]
        responses[0].json.return_value = {"candles": first_page}
        responses[1].json.return_value = {"candles": second_page}
        session = session_class.return_value.__enter__.return_value
        session.get.side_effect = responses

        data = fetch_oanda_candles(
            "EUR_USD",
            "test-token",
            pd.Timestamp("2026-01-01T00:00:00Z"),
            last_timestamp + pd.Timedelta(minutes=10),
        )

        self.assertEqual(len(data), MAX_CANDLES_PER_REQUEST + 1)
        self.assertEqual(session.get.call_count, 2)
        second_start = session.get.call_args_list[1].kwargs["params"]["from"]
        self.assertEqual(
            second_start,
            (last_timestamp + pd.Timedelta(minutes=5)).isoformat().replace(
                "+00:00", "Z"
            ),
        )

    @patch("oanda_data.requests.Session")
    def test_rejects_responses_without_candles(self, session_class):
        response = Mock()
        response.json.return_value = {}
        session = session_class.return_value.__enter__.return_value
        session.get.return_value = response

        with self.assertRaises(OandaDataError):
            fetch_oanda_candles(
                "EUR_USD",
                "test-token",
                pd.Timestamp("2026-12-09T12:00:00Z"),
                pd.Timestamp("2026-12-09T12:10:00Z"),
            )

    def test_rejects_history_that_does_not_cover_requested_five_year_range(self):
        data = pd.DataFrame(
            {"Close": [1.1]},
            index=pd.DatetimeIndex(["2022-01-09T00:00:00Z"]),
        )

        with self.assertRaisesRegex(OandaDataError, "five years are not available"):
            validate_history_coverage(
                data,
                pd.Timestamp("2022-01-01T00:00:00Z"),
                pd.Timestamp("2026-12-01T00:00:00Z"),
            )

    def test_accepts_history_with_weekend_boundary_gaps(self):
        data = pd.DataFrame(
            {"Close": [1.1, 1.2]},
            index=pd.DatetimeIndex(
                ["2022-01-02T00:00:00Z", "2026-12-01T00:00:00Z"]
            ),
        )

        validate_history_coverage(
            data,
            pd.Timestamp("2022-01-01T00:00:00Z"),
            pd.Timestamp("2026-12-05T00:00:00Z"),
        )


if __name__ == "__main__":
    unittest.main()
