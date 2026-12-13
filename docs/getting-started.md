# Set up and run Infra-Calc

Install uv and run from the repository root. The checkout selects Python 3.15.2
and locks the NumPy and Matplotlib versions used by the generator.

```sh
uv sync --locked
uv run --locked python run.py
```

The driver generates PNGs and JSON in `visualizations/`, writes the browser
precomputations in `js/precalculated/results.js`, and ensures
`index.html` loads them. It serves the checkout on the first available
loopback port starting at 8000 and opens the dashboard in your browser.
If the browser does not open, use the printed HTTP URL.

Use `--gpu N` to select one of the bundled scenarios. The generator runs on a
CPU using the chosen row's purchase price, VRAM and power assumptions. The
driver lists the available models when it starts. Use
`uv run --locked python run.py --help` to inspect the options without generating
files. The driver selects the first row by default and when the requested
number is outside the available range.

For an offline generation run on the bundled H100 scenario, use the
noninteractive Matplotlib backend and generate the inputs without the server.

```sh
MPLBACKEND=Agg uv run --locked python run.py --gpu 3 --generate-only
```

Serve the checked-in dashboard without regenerating its charts by running
`uv run --locked python -m http.server 8000 --bind 127.0.0.1` from the
repository root. Browse to `http://127.0.0.1:8000/`. JavaScript modules load over
HTTP, and the dashboard loads Chart.js from its declared CDN URL.
The checked-in chart and result files reflect the scenario used when they
were last generated. Run the H100 command above to update the files for
the manuscript scenario before serving them.

Use the form for an interactive estimate. Edit `DEFAULT_PARAMS` in
[run.py](../run.py) to change the generator defaults. Generated chart and
precomputation files live alongside the app, so use a disposable checkout
for a manuscript build.

## Run the report tests

Run the serialization tests from the repository root after the locked setup.

```sh
uv run --locked python -m unittest discover -s tests -v
```

The tests check that each minimum-price point has no finite payback, that
reports preserve finite payback values and write `null` for unavailable
payback, and that serialization rejects unexpected non-finite values.

## Run the browser calculation tests

From the repository root, run the ROI regressions with Node’s built-in test
runner. They exercise the browser modules without installing Node packages.

```sh
node --test tests/test_browser_roi.mjs
```

[Documentation index](README.md)
