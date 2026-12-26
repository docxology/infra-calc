# Verification guide — Infra-Calc

Run the repository checks from a clean checkout:

```bash
python -m unittest discover -s tests -v && node --test tests/test_browser_roi.mjs
```

Record both the exact command and observed outcome in the PR or release note.
See [docs/verification.md](../verification.md) for the maintained verification record.
