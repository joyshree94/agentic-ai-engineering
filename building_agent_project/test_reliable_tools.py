import json
import unittest
import requests

from unittest.mock import patch, Mock
from reliable_tools import get_reliable_weather


class TestReliableWeather(unittest.TestCase):

    # Test 1: Successful recovery after timeout
    @patch("reliable_tools.time.sleep")
    @patch("reliable_tools.requests.get")
    def test_retry_success(self, mock_get, mock_sleep):

        response = Mock()

        response.json.return_value = {
            "current": {
                "temperature_2m": 10.5,
                "time": "2026-01-15T10:00"
            },
            "timezone": "Europe/Berlin"
        }

        mock_get.side_effect = [
            requests.exceptions.Timeout(),
            response
        ]

        result = json.loads(
            get_reliable_weather.invoke({
                "city": "Berlin"
            })
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["attempts"], 2)

    # Test 2: Maximum attempts reached
    @patch("reliable_tools.time.sleep")
    @patch("reliable_tools.requests.get")
    def test_retry_exhausted(self, mock_get, mock_sleep):

        mock_get.side_effect = requests.exceptions.Timeout()

        result = json.loads(
            get_reliable_weather.invoke({
                "city": "Berlin"
            })
        )

        self.assertFalse(result["ok"])
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(mock_get.call_count, 3)

    # Test 3: Invalid city
    def test_invalid_city(self):

        result = json.loads(
            get_reliable_weather.invoke({
                "city": "Paris"
            })
        )

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "invalid_input")

    # Test 4: Unexpected API response
    @patch("reliable_tools.requests.get")
    def test_invalid_response(self, mock_get):

        response = Mock()

        response.json.return_value = {}

        mock_get.return_value = response

        result = json.loads(
            get_reliable_weather.invoke({
                "city": "Berlin"
            })
        )

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "invalid_response")


if __name__ == "__main__":
    unittest.main()