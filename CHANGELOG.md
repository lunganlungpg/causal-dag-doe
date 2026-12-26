# Changelog

## Unreleased

- Fixed: one missing measurement (NaN) made `orient` reverse arrows, because a p-value of NaN counted as "no effect". `effect`, `orient` and `fit_linear` now leave missing measurements out, variable by variable.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
