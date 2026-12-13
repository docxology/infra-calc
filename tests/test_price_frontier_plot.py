import unittest

from matplotlib.figure import Figure

from run import shade_price_frontier


class PriceFrontierPlotTests(unittest.TestCase):
    def test_profit_shading_is_above_the_break_even_price(self):
        axes = Figure().subplots()
        shade_price_frontier(axes, [1, 2, 3], [20, 10, 7], upper_limit=24)

        zones = {
            collection.get_label(): collection.get_paths()[0]
            for collection in axes.collections
        }
        self.assertEqual(set(zones), {"Profit Zone", "Loss Zone"})
        self.assertTrue(zones["Profit Zone"].contains_point((2, 23)))
        self.assertFalse(zones["Profit Zone"].contains_point((2, 5)))
        self.assertTrue(zones["Loss Zone"].contains_point((2, 5)))
        self.assertFalse(zones["Loss Zone"].contains_point((2, 23)))
