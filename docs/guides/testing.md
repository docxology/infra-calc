# Testing

Install uv and Node.js. CI uses Python 3.15.2 and Node.js 22. From the
repository root, run both suites with the [test launcher](../../run.sh).

```sh
./run.sh
```

The launcher runs Python's `unittest` discovery in the locked uv environment
first. It checks the calculations, serialized results and price frontier.
If that succeeds, Node's built-in test runner checks the browser calculator
and ROI display. No npm install is needed.

See the [verification record](../verification.md) to run a suite separately.
Keep tests deterministic and offline, using real files or temporary fixtures.
