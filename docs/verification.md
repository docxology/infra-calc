# Verification record — Infra-Calc

## Local commands

Run `./run.sh` from the repository root or run each suite separately.

```sh
uv run --locked python -m unittest discover -s tests -v
node --test tests/test_browser_roi.mjs
```

## Expectations

- Run the commands above on the exact commit under review.
- Record exact commands and results in PR descriptions and [CHANGELOG.md](../CHANGELOG.md).
- Keep documentation links valid. Match the development version in
  [pyproject.toml](../pyproject.toml), [CITATION.cff](../CITATION.cff),
  [codemeta.json](../codemeta.json), the [manuscript](manuscript/config.yaml)
  and the newest version heading in the [changelog](../CHANGELOG.md).
