# Verification record — Infra-Calc

## Local commands

```bash
python -m unittest discover -s tests -v && node --test tests/test_browser_roi.mjs
```

## Expectations

- Run the commands above on the exact commit under review.
- Record exact commands and results in PR descriptions and [CHANGELOG.md](../CHANGELOG.md).
- Keep documentation links valid and release metadata consistent across `pyproject.toml`/`package.json`, `CITATION.cff`, `CHANGELOG.md` and `codemeta.json`.
