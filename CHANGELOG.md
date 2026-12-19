# CHANGELOG

PyPI grscheller.boring-math project.

## Semantic Versioning

Strict 3 digit semantic versioning.

- **MAJOR** version incremented for incompatible API changes
- **MINOR** version incremented for backward compatible added functionality
- **PATCH** version incremented for backward compatible bug fixes

See [Semantic Versioning 2.0.0](https://semver.org).

## Releases and other important milestones

### Version 5.0.1 - PyPI release date 2026-12-19

Removed `releases.rst` from the docs. Redundant with the PyPI release
history and an ongoing maintenance burden. No API changes.

### Version 5.0.0 - PyPI release date 2026-12-01

Part of the coordinated boring-math 5.0.0 PyPI release. Start of a
new rolling release series capped at `>=5.0,<6`.

- requires Python 3.14+, PEP 649/749 deferred annotations
- declared missing dependency `pythonic-fp-iterables`; 1.0.0
  imported it without declaring it
- dependencies capped: pythonic-fp `>=6,<7`,
  boring-math-special-functions `>=5.0,<6`
- docstrings brought to the current Sphinx standard
- docs now built like the Pythonic FP projects: current and
  previous PyPI releases published on GH-Pages

Also removed `CHANGELOG.rst`. This will break some PyPI CHANGELOG
links for previous releases.

### Version 1.0.0 - PyPI release date 2026-04-20

Drawing upon special functions.

- added Beta and Poisson distributions, with tests
- Beta CDF integrated numerically via the trapezoidal method,
  sample space [0, 1]
- docstrings homogenized across the boring-math projects
- pyproject.toml modernized; `[build-system]` moved to the top

### Version 0.8.1 - PyPI release date 2025-10-11

Prepared for Sphinx documentation.

- removed `from __future__ import annotations` imports
- docstrings updated for Sphinx, fixed a mangled `.. note::` directive
- pyproject.toml updated for release doc generation

### Version 0.8.0 - PyPI release date 2025-08-04

Minimal code changes, redid infrastructure similarly to what was
done for pythonic-fp. Still need to switch over to Sphinx for docs.

### Version 0.7.1 - PyPI release date 2025-07-14

Fixed munged CHANGELOG and Documentation links for PyPI

### Version 0.7.0 - PyPI release date 2025-07-14

First version to use pythonic_fp namespace, no longer using dtools
namespace packages.

### Version 0.5.0 - PyPI release date 2025-01-21

- First PyPI release as bm.probability-distributions
- new doc location is
  [here](https://grscheller.github.io/boring-math-docs/)

### Version 0.4.7 - PyPI release date 2024-11-18

- Some minor additions
- consistency changes across all grscheller namespace PyPI repos
