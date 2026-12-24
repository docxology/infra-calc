import json
import unittest
from pathlib import Path

from run import (
    DEFAULT_PARAMS,
    DEFAULT_GPU_MODEL,
    calculate_max_concurrent_threads,
    calculate_monthly_costs,
    calculate_monthly_revenue,
    calculate_profitability,
    generate_price_frontier_data,
    generate_profit_over_time_data,
    serialize_results,
)


class CalculationModelTests(unittest.TestCase):
    def test_max_concurrent_threads_reports_infeasible_allocations(self):
        self.assertEqual(calculate_max_concurrent_threads(24, 40), 0)
        self.assertEqual(calculate_max_concurrent_threads(80, 40), 2)
        self.assertEqual(calculate_max_concurrent_threads(24, 0), 0)

    def test_zero_hardware_cost_reports_unavailable_roi(self):
        result = calculate_profitability(100, 50, 0, 1)
        self.assertIsNone(result["roi"])
        self.assertEqual(result["break_even_time_months"], 0)

    def test_payback_and_cumulative_profit_use_cash_flow(self):
        params = {
            **DEFAULT_PARAMS,
            "charge_per_minute": 200 / (12 * 60 * 30),
            "utilization_rate": 12,
            "concurrent_threads": 1,
            "gpu_cost": 1200,
            "cpu_cost": 0,
            "ram_cost": 0,
            "other_hardware": 0,
            "hardware_lifespan": 1,
            "electricity_cost": 0,
            "power_consumption": 0,
            "maintenance_cost": 0,
        }
        costs = calculate_monthly_costs(params)
        revenue = calculate_monthly_revenue(params["charge_per_minute"], params["utilization_rate"], 1)
        profitability = calculate_profitability(
            revenue,
            costs["total_monthly_cost"],
            costs["total_hardware_cost"],
            params["hardware_lifespan"],
            operating_cost=costs["electricity_cost_monthly"] + costs["maintenance_cost"],
        )

        self.assertAlmostEqual(profitability["break_even_time_months"], 6)
        self.assertAlmostEqual(profitability["roi"], 100)

        series = generate_profit_over_time_data(params, revenue, costs)
        self.assertAlmostEqual(series["cumulative_profit"][0], -1200)
        self.assertAlmostEqual(series["cumulative_profit"][1], -1000)
        self.assertAlmostEqual(series["cumulative_profit"][6], 0)
        self.assertAlmostEqual(series["cumulative_profit"][12], 1200)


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


class GeneratedInterfaceTests(unittest.TestCase):
    def test_generated_script_does_not_install_demo_handlers(self):
        script = Path("js/precalculated/results.js").read_text(encoding="utf-8")
        for forbidden in ("estimatedRoi", "For demo purposes", "Results Pre-calculated"):
            self.assertNotIn(forbidden, script)

    def test_browser_form_has_no_inference_time_control(self):
        html = Path("index.html").read_text(encoding="utf-8")
        self.assertNotIn('id="inference-time"', html)
        self.assertNotIn("inference-time", html)
