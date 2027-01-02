# Changelog

All notable changes to this project are documented here.

## [Unreleased]

### Changed

- Reduced public project metadata to seven fields and added a manifest test.

### Added
- Added a public project identifier and an empty Sidecar lock. The verification tests check both metadata links.
- Both the Python and Node.js suites passed with `./run.sh`.

### Fixed

- Reject stale manuscript renders when the configuration or bibliography changes.
- Report malformed render manifests and missing source or output digest maps.

## [2026.12.29] (planned)

### Changed

- Adopt calendar versions for development and preserve earlier release identifiers.

### Fixed

- Run the locked Python and browser suites from `./run.sh` and the testing
  guides ([#42](https://github.com/docxology/infra-calc/issues/42)).
- Link to the actual project metadata in the verification guide
  ([#43](https://github.com/docxology/infra-calc/issues/43)).

### Verification

- `uv run --locked python -m unittest discover -s tests -v` passed 18 Python tests.
- `node --test tests/test_browser_roi.mjs` passed 8 browser-model tests.

## [0.1.0] - 2026-12-25

### Added
- Standardized docxology public-repository documentation, release metadata, tests/CI records and verification.
