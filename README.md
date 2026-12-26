# Infra-Calc

Model the economics of serving an LLM locally. Infra-Calc estimates revenue,
hardware depreciation, electricity and maintenance from configurable operating
assumptions. Its browser calculator compares scenarios, and the Python driver
generates price frontiers, heatmaps and GPU comparisons.

![Profitability heatmap by thread count and per-minute price](visualizations/heatmap_threads_vs_price.png)

```sh
uv sync --locked
uv run --locked python run.py --gpu 3
```

Select the bundled GPU scenario with `--gpu N`; it sets the hardware cost,
power draw and VRAM capacity used for the calculation. The bundled default
row (RTX 5090, 24 GB) cannot hold the default 40 GB model, so it stops with an
infeasible-configuration message. `--gpu 3` selects the H100 row used by the
worked example.

[Documentation](docs/README.md) · [Model and assumptions](docs/model.md) · [Software manuscript](docs/manuscript/README.md)

[License](LICENSE) · [Citation](CITATION.cff)

## Tests

Run the offline test suite for this repository (see [docs/verification.md](docs/verification.md)).
