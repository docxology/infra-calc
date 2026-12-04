import json
import unittest

from run import DEFAULT_PARAMS, DEFAULT_GPU_MODEL, calculate_monthly_costs, generate_price_frontier_data, serialize_results


class ResultsSerializationTests(unittest.TestCase):
    def test_minimum_prices_have_no_finite_payback(self):
        costs = calculate_monthly_costs(DEFAULT_PARAMS, DEFAULT_GPU_MODEL)
        frontier = generate_price_frontier_data(DEFAULT_PARAMS, costs, DEFAULT_GPU_MODEL)
        self.assertEqual(frontier["break_even_times"], [float("inf")] * 24)

    def test_unavailable_payback_is_null_and_finite_payback_stays_numeric(self):
        no_payback = float("inf")
        for payback, expected in ((no_payback, None), (19.25, 19.25)):
            with self.subTest(payback=payback):
                results = {
                    "profitability": {"break_even_time_months": payback},
                    "price_frontier": {"break_even_times": [no_payback, 28.5]},
                }
                report = json.loads(serialize_results(results), parse_constant=self.fail)

                self.assertEqual(report["profitability"]["break_even_time_months"], expected)
                self.assertEqual(report["price_frontier"]["break_even_times"], [None, 28.5])
                self.assertEqual(results["profitability"]["break_even_time_months"], payback)
                self.assertEqual(results["price_frontier"]["break_even_times"], [no_payback, 28.5])

    def test_unexpected_nonfinite_values_are_rejected(self):
        results = {
            "monthly_revenue": float("nan"),
            "profitability": {"break_even_time_months": 19.25},
            "price_frontier": {"break_even_times": []},
        }

        with self.assertRaises(ValueError):
            serialize_results(results)
