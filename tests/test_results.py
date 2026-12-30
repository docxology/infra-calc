import json
import re
import tomllib
import unittest
from pathlib import Path

from run import (
    DEFAULT_PARAMS,
    DEFAULT_GPU_MODEL,
    GPU_MODELS,
    calculate_max_concurrent_threads,
    calculate_monthly_costs,
    calculate_monthly_revenue,
    calculate_profitability,
    generate_price_frontier_data,
    generate_profit_over_time_data,
    resolve_scenario_params,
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

    def test_payback_stops_at_the_replacement_boundary(self):
        within_lifespan = calculate_profitability(
            100, 0, 1200, 1, operating_cost=0
        )
        beyond_lifespan = calculate_profitability(
            100, 0, 1800, 1, operating_cost=0
        )

        self.assertAlmostEqual(within_lifespan["break_even_time_months"], 12)
        self.assertEqual(beyond_lifespan["break_even_time_months"], float("inf"))

    def test_resolve_scenario_params_applies_gpu_row(self):
        gpu = GPU_MODELS[2]  # H100
        scenario = resolve_scenario_params(DEFAULT_PARAMS, gpu)

        self.assertEqual(scenario["gpu_cost"], gpu["cost"])
        self.assertEqual(scenario["power_consumption"], gpu["power_w"])
        self.assertEqual(scenario["concurrent_threads"], 2)

    def test_bundled_gpu_scenarios_do_not_claim_unrecoverable_payback(self):
        for gpu in (GPU_MODELS[2], GPU_MODELS[4]):
            with self.subTest(gpu=gpu["name"]):
                scenario = resolve_scenario_params(DEFAULT_PARAMS, gpu)
                costs = calculate_monthly_costs(scenario, gpu)
                revenue = calculate_monthly_revenue(
                    scenario["charge_per_minute"],
                    scenario["utilization_rate"],
                    scenario["concurrent_threads"],
                )
                profitability = calculate_profitability(
                    revenue,
                    costs["total_monthly_cost"],
                    costs["total_hardware_cost"],
                    scenario["hardware_lifespan"],
                    operating_cost=costs["electricity_cost_monthly"] + costs["maintenance_cost"],
                )
                self.assertEqual(profitability["break_even_time_months"], float("inf"))


class ResultsSerializationTests(unittest.TestCase):
    def test_zero_capacity_frontier_has_no_finite_payback(self):
        costs = calculate_monthly_costs(DEFAULT_PARAMS, DEFAULT_GPU_MODEL)
        frontier = generate_price_frontier_data(DEFAULT_PARAMS, costs, DEFAULT_GPU_MODEL)
        self.assertEqual(frontier["min_prices"], [None] * 24)
        self.assertEqual(frontier["break_even_times"], [float("inf")] * 24)

    def test_feasible_minimum_price_uses_shared_payback(self):
        gpu = GPU_MODELS[2]  # H100
        scenario = resolve_scenario_params(DEFAULT_PARAMS, gpu)
        costs = calculate_monthly_costs(scenario, gpu)
        frontier = generate_price_frontier_data(scenario, costs, gpu)
        lifespan_months = scenario["hardware_lifespan"] * 12

        self.assertTrue(all(price is not None for price in frontier["min_prices"]))
        for months in frontier["break_even_times"]:
            self.assertAlmostEqual(months, lifespan_months)

        hours = 12
        index = hours - 1
        min_price = frontier["min_prices"][index]
        revenue = min_price * hours * 60 * 30 * scenario["concurrent_threads"]
        operating_cost = costs["electricity_cost_monthly"] + costs["maintenance_cost"]
        summary = calculate_profitability(
            revenue,
            costs["total_monthly_cost"],
            costs["total_hardware_cost"],
            scenario["hardware_lifespan"],
            operating_cost=operating_cost,
        )
        self.assertAlmostEqual(
            frontier["break_even_times"][index],
            summary["break_even_time_months"],
        )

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

    def test_generated_form_uses_selected_gpu_scenario(self):
        report = json.loads(Path("visualizations/results.json").read_text(encoding="utf-8"))
        script = Path("js/precalculated/results.js").read_text(encoding="utf-8")
        gpu_cost = report["monthly_costs"]["gpu_cost"]
        power = report["monthly_costs"]["power_consumption"]
        threads = report["constrained_threads"]

        self.assertIn(f"document.getElementById('gpu-cost').value = {gpu_cost};", script)
        self.assertIn(f"document.getElementById('power-consumption').value = {power};", script)
        self.assertIn(f"document.getElementById('concurrent-threads').value = {threads};", script)
        self.assertIn(f"document.getElementById('roi-threads').value = {threads};", script)


class QuickstartTests(unittest.TestCase):
    def test_public_manifest_contains_only_project_metadata(self):
        with Path(".docxology/manifest.toml").open("rb") as stream:
            manifest = tomllib.load(stream)
        self.assertEqual(
            manifest,
            {
                "schema_version": 1,
                "repo_id": "infra-calc",
                "repo_name": "infra-calc",
                "owner": "",
                "orcid": "",
                "tags": [],
                "license_note": "",
            },
        )

    def test_readme_quickstart_selects_a_feasible_gpu(self):
        readme = Path("README.md").read_text(encoding="utf-8")
        match = re.search(r"uv run --locked python run\.py(?: --gpu (\d+))?", readme)
        self.assertIsNotNone(match)
        gpu_number = int(match.group(1)) if match.group(1) else 1
        gpu = GPU_MODELS[gpu_number - 1]
        capacity = calculate_max_concurrent_threads(
            gpu["memory_gb"], DEFAULT_PARAMS["vram_required"]
        )
        self.assertGreater(capacity, 0)

    def test_verification_links_resolve_to_project_files(self):
        guide = Path("docs/verification.md")
        links = re.findall(r"\]\(([^)#]+)\)", guide.read_text(encoding="utf-8"))
        self.assertIn("../pyproject.toml", links)
        self.assertIn("../.docxology/manifest.toml", links)
        self.assertIn("../.docxology/.sidecar-lock.toml", links)
        for target in links:
            with self.subTest(target=target):
                self.assertTrue((guide.parent / target).is_file())


class WorkflowPolicyTests(unittest.TestCase):
    def test_launcher_and_verification_use_both_ci_suites(self):
        workflow = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
        launcher = Path("run.sh").read_text(encoding="utf-8").splitlines()
        guide = Path("docs/verification.md").read_text(encoding="utf-8").splitlines()
        for command in (
            "uv run --locked python -m unittest discover -s tests -v",
            "node --test tests/test_browser_roi.mjs",
        ):
            with self.subTest(command=command):
                self.assertIn("run: " + command, workflow)
                self.assertIn(command, launcher)
                self.assertIn(command, guide)


    def test_workflow_pins_actions_and_limits_permissions(self):
        workflow = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("permissions:\n  contents: read", workflow)
        for line in workflow.splitlines():
            if "uses:" in line:
                action = line.split("uses:", 1)[1].strip().split()[0]
                self.assertRegex(action, r"^[^@]+@[0-9a-f]{40}$", f"unpinned action: {action}")
        self.assertTrue(Path(".github/dependabot.yml").exists())
