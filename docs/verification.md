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

## Public project metadata

The [manifest](../.docxology/manifest.toml) identifies `infra-calc` by its
public repository name. The [installation lock](../.docxology/.sidecar-lock.toml)
has no recipients or sealed files. Neither file changes calculator inputs.
The Python suite checks that both links resolve to files in the checkout.

The metadata test also reads the seven manifest fields and verifies the public
repository identifier, empty attribution and empty tags.
