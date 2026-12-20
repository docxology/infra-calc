# Infra-Calc interfaces

## Scenario driver

Run [`run.py`](../../run.py) from the checkout root. `--gpu N` selects a
bundled hardware row by its one-based index. The driver uses the first row
when the option is absent or outside the available range. The current
capacity calculation reports at least one thread even when the selected model
exceeds available memory. That result does not establish hardware feasibility.

`--generate-only`
writes the same scenario outputs without starting the local server or opening
a browser. The default mode serves the checkout as static files on loopback.
See the [setup guide](../getting-started.md) for the locked commands.

| Generated output | Contract |
| --- | --- |
| `visualizations/results.json` | Includes the selected hardware row, constrained threads, computed costs and revenue, profitability, the price frontier, and plot data. The serializer writes unavailable positive-infinite payback values as `null` in the summary and price frontier. Other non-finite values fail strict JSON encoding. |
| `visualizations/*.png` | Charts generated from the model inputs. The manuscript recipe stages the selected heatmap and scenario JSON in its separate render checkout. |
| `js/precalculated/results.js` | Generated browser script containing the serialized result and UI initialization. The driver also checks that the HTML loads this script, updating the page when required. |

## Browser modules

[index.html](../../index.html) loads the precomputed browser script and the
interactive modules and loads Chart.js for charts. The generated script also
attaches its own ROI handlers. On the shipped page, moving the ROI sliders can
display the generated demo estimate in place of the browser model result, and
the Calculate button can display a demo alert without recalculating. See
[IC-01 in the backlog](../development/backlog.md) for the affected handlers.

| Module | Interface |
| --- | --- |
| [calculator.js](../../js/calculator.js) | `calculateAll(params)` assembles the browser scenario result. The module exports the underlying electricity, depreciation, revenue, cost, profitability, minimum charge, price frontier and time-series functions. |
| [main.js](../../js/main.js) and [default-configs.js](../../data/default-configs.js) | Connect the DOM and form values to the calculator and supply bundled browser presets, rate assumptions and model memory requirements. |
| [roi-calculator.js](../../js/roi-calculator.js) and [heatmap.js](../../js/heatmap.js) | Recalculate the ROI view and produce and display a two-axis scenario grid. |
| [charts.js](../../js/charts.js), [chart-manager.js](../../js/chart-manager.js), and [chart-plugins.js](../../js/chart-plugins.js) | Format and display results, manage chart instances, and register display plugins. |
| [debug.js](../../js/debug.js) | Logs diagnostics for supplied scenario parameters. |

The [model guide](../model.md) defines input units and calculation
assumptions. Payback currently uses monthly profit after depreciation, and the
cumulative series records the balance before applying the current month's
activity. See IC-03 in the [backlog](../development/backlog.md). The [reproduction guide](../reproduction/manuscript.md)
connects the generated files to manuscript verification.
