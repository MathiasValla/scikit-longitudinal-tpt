# Scikit-longitudinal’s TpT splitter: growing decision trees along the
time dimension of longitudinal data
Mathias Valla, Simon Provost
2026-11-26

*How to fit and read a Time-penalized Tree in scikit-longitudinal, using
public follow-up data on primary biliary cholangitis.*

[![build and
publish](https://github.com/MathiasValla/scikit-longitudinal-tpt/actions/workflows/build.yml/badge.svg)](https://github.com/MathiasValla/scikit-longitudinal-tpt/actions/workflows/build.yml)
[![Creative Commons
License](https://i.creativecommons.org/l/by/4.0/80x15.png)](http://creativecommons.org/licenses/by/4.0/)

### Title

Scikit-longitudinal’s TpT splitter: growing decision trees along the
time dimension of longitudinal data

### Authors

- Mathias Valla (Chaire DIALog, Institut Louis Bachelier, Paris, France)
- Simon Provost (School of Computing, University of Kent)

### Abstract

Two patients can have the same measurement at their last visit, even
though it has been rising for one and falling for the other. A tree
fitted to the last visit alone loses that distinction. A Time-penalized
Tree (TpT) chooses a measurement and a visit at each split, favoring
earlier visits when the gains are close and routing shorter follow-up
records to separate leaves. We show how to fit and read these trees in
scikit-longitudinal. Our case study uses public Mayo Clinic data on
primary biliary cholangitis to predict death or liver transplantation
between years five and ten from the first five years of follow-up. The
fitted tree selects albumin and bilirubin at different visits and has
two leaves for patients who lack the requested visit. In an exploratory
comparison among 108 patients with known ten-year status, mean
out-of-fold ROC AUC across ten five-fold repeats was 0.815 for TpT and
0.723 for CART given only the last visit.

### Repository layout

- `main.qmd`: Quarto source for the article.
- `scripts/reproduce.sh`: builds the environment and renders the
  article.
- `environment.yml`: specified Python environment used for the examples.
- `setup-env-ci.sh`: environment-setup hook for Computo’s GitHub Actions
  workflow.
- `setup-render-ci.sh`: render-step hook for Computo’s GitHub Actions
  workflow.
- `scripts/build_tpt_backend.py`: rebuilds the pinned backend with the
  article’s TpT duration-routing correction.
- `analysis/tpt_case_study.py`: prepares the landmark cohort, fits and
  evaluates the models, and draws the figures.
- `data/raw/pbcseq.csv`: public data snapshot used in the article.

### Reproducibility

With Conda, Quarto and LaTeX available, run `bash scripts/reproduce.sh`.
The script builds the article’s backend and renders HTML and PDF against
the included data snapshot. To use an already downloaded copy of the
backend source archive, set `TPT_BACKEND_SDIST` to its path; the script
checks the SHA-256 digest whether the archive is local or downloaded.
