# Changelog

## Unreleased

- The live page is easier to read and to use: darker links, menu links that are easier to hit. It passes the axe-core check for WCAG 2.2 AA.

- Fixed: one missing measurement (NaN) made `orient` reverse arrows, because a p-value of NaN counted as "no effect". `effect`, `orient` and `fit_linear` now leave missing measurements out, variable by variable.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
