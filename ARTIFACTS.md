# Repository and local-artifact policy

This file separates material intended for GitHub from data and generated files
that remain local. The policy is implemented by the root .gitignore.

## Commit to GitHub

| Path | Purpose |
|---|---|
| README.md | Public project overview and reproducibility entry point |
| ARTIFACTS.md | Version-control and artifact policy |
| requirements.txt | CPU/test dependencies |
| index.html, .nojekyll | GitHub Pages entry point |
| training_free/ | Current experiment, selector, oracle, and report code |
| heatmaps/ | Normal-reference heatmap baseline |
| sam_feedback/ | Legacy iterative SAM baseline used by tests/comparisons |
| runpod/ | Optional GPU setup and legacy baseline runner |
| tests/ | 38 deterministic CPU tests |
| reports/carinthia_s_final_report.html | Self-contained portfolio report |
| reports/carinthia_s_final_report.md | Report interpretation and provenance |
| reports/carinthia_s_final_report.metrics.json | Derived machine-readable analysis |

The generated HTML embeds its eight qualitative images as base64, so no image
asset directory is required for the public report.

## Keep local; do not commit

Approximate sizes refer to the audited workspace on 2026-08-24.

| Path | Approx. size | Reason |
|---|---:|---|
| checkpoints/ | 2.4 GB | Upstream SAM weights; exceeds GitHub limits |
| .venv/ | 894 MB | Machine-specific Python environment |
| .venv_cpu/ | 931 MB | Machine-specific Python environment |
| data/ | 152 MB | Upstream Carinthia-S images and masks |
| outputs_*/ | about 100 MB | Reproducible masks, caches, logs, and experiment outputs |
| exports_existing/ | 22 MB | Redundant archive of generated results |
| Python cache folders | about 4 MB | Recreated automatically |
| HANDOFF.md, plan.md | small | Internal work notes, stale in places |

The dataset should be obtained from the official Carinthia-S Zenodo record.
SAM checkpoints should be downloaded from the official Segment Anything
release location. Upstream licenses and citation requirements apply.

## Optional release artifacts

For a reproducibility release, publish the following separately through a
GitHub Release, Zenodo, or another artifact store rather than the main Git
history:

- exact split manifest and calibration configuration;
- canonical per-sample CSV files;
- selector model and frozen policy;
- final candidate masks;
- full logs with environment metadata.

The current public HTML, Markdown guide, and metrics JSON are sufficient to
review the portfolio result without downloading those artifacts. Rebuilding
the HTML from scratch requires the local dataset plus the ignored experiment
outputs described in reports/carinthia_s_final_report.md.

## Safe staging check

After initializing Git, inspect the upload set before committing:

~~~bash
git status --short --ignored
git add --dry-run .
~~~

No dataset image, checkpoint, virtual environment, experiment output directory,
archive, log, or Python cache should appear in the non-ignored list.
