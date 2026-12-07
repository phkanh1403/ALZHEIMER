# Changes in v10 (peer-review revision, 07/12/2026)

Primary results are unchanged: the main cross-validation and the test evaluation reproduce every value of v9
(`runs/cv/main_deltas.csv`, `runs/test_deltas.csv`); the new rows and files below are added next to them. All additions
are exploratory and were made after the results had been seen (logged in `config/protocol.json`).

## Analyses

- **S11 · scan choice from scans up to the visit.** `Sources(root, scan_rule='asof')` chooses between same-day
  1.5T and 3T scans using only scans dated on or before each visit (the main rule, `'history'`, uses the whole scan
  history). Population statistics for the preprocessing parameters are unchanged, so S11 isolates the effect on visit
  features. New spec `S11` in `mci_risk/analyses.py`: the main analysis rerun with the `'asof'` rule (`as_main=True`:
  same models, onset draws, random visits and bootstrap size as the main analysis).
- **S6 · repeated onset draws.** The main analysis scores every fold with 20 extra onset draws from M0 for intervals
  crossing the time point (own random stream, so the other scopes are unchanged); `cv.draw_deltas` gives M3 − M2 with a
  bootstrap over repeat, draw and participant. Rows `M3 − M2 [draws]` in `main_deltas.csv` and `test_deltas.csv`
  (50 draws on the test set); spread of the per-draw estimates in `runs/cv/label_draws_spread.csv` and
  `runs/test_label_draws_spread.csv`.
- **`supplementary.py`** (new step after `evaluate.py`), aggregated output in `runs/supplementary/`:
  `s11_audit.json`, `s11_test_deltas.csv` (final models refitted under S11), `population.json` (participants kept for
  the paired comparison vs excluded, train and test, and the visit-level comparison), `calibration_slopes.csv`
  (10/5 groups, clipping, dropping groups without events, IPCW logistic) and `recalibration.json` (individual-level
  recalibration slope, `metrics.recalibration_slope`).

## App (Streamlit and web)

- `risk.default_model`: the default estimate uses M2 instead of M3 when both apply; M3 stays selectable and in the
  comparison. Patient list column “Model used”; the web marks the default model as “recommended” and the API returns
  `most_complete_model` next to `best_model`.

## Tests

- `tests/test_supplementary.py`: default model, recalibration slope recovers a known slope, grouped/logistic slopes
  on calibrated data, label-draw differences, and (with ADNI data) the `'asof'` scan rule uses only scans up to the visit.
- API test updated for the M2 default. With the data present: 103 system tests and 11 API tests pass on Python 3.10.

# Changes in v9 (web interface fixes, 30/11/2026)

No model, analysis or reported result changes: `runs/` model and result files are unchanged. The training tables
were rebuilt from `data/train` with the frozen preprocessing parameters (`train.py --inputs-only`; refitting the
parameters gives the saved values to within 1e-14).

## Web app (`../web`)

The web interface added after v8 was a static mock-up: hard-coded patients and numbers, no ZIP upload, a truncated
`lib/api.ts` (hidden by `ignoreBuildErrors`), and a calibration "chart" drawn with CSS (5 fixed dots and a skewed
diagonal). The frontend is rewritten on the same visual design and wired to the backend:

- **ADNI ZIP import restored** (Patient list): upload, progress, and a result line (added / updated / skipped
  training participants / names found in the data). Large lists are paged.
- **ADNI training data (80%) in Patient risk**: a "My patients | ADNI training data (80%)" switch; searchable,
  filterable, paged list of the 1,166 training participants (4,388 MCI visits); for one participant the risk
  assessment of any MCI visit, the clinical-model risk across visits and a table of the model inputs at every visit.
- **Patient names**: a name in the data (or typed by the clinician) is shown; otherwise `<No.>-<dd/mm/yyyy>`
  (e.g. `1-30/11/2026`), a running number that is never reused plus the day the record was added. The name is
  optional in Add patient (web and Streamlit).
- **Calibration by risk decile** now plots the real 10 risk groups per model from `runs/test_calibration.csv`
  (held-out test set, Turnbull observed rates) with the identity line, for each time frame, next to the
  predicted ÷ observed ratio. Accuracy, decision curve, confusion matrix, model profiles, the repeat-MRI verdict and
  the Study cohort page show the real results instead of placeholder numbers.
- Patient risk shows what the Streamlit page shows: risk with 95% range for 1–3 years, band, cohort position,
  drivers, values used and their dates, the model choice, why richer models are unavailable, the four-model
  comparison and the plain-language summary (from `mci_risk/narrative.py`).

## Backend (`../web/backend`)

- Split into `runtime.py` (system location, cached results), `assessment.py` (one visit → full assessment),
  `results.py` (performance and cohort summaries), `feedback.py` and a thin `api.py`.
- Uses the system's own validation (`manual_entry`), ADNI import, partition and patient store; the web and Streamlit
  apps share one patient list. Hippocampal volumes are in mm³, as in Streamlit (the old API expected cm³).
- New routes: `/meta`, `/patients/{id}`, `/training-cohort`, `/training-cohort/{rid}`; `/cohort` computes the
  study-cohort summaries from the training data instead of returning fixed numbers.
- Unused dependencies removed (Vercel analytics, shadcn, base-ui, …); `next build` type-checks again.

## Study cohort in two parts (web and Streamlit)

- **ADNI training data (80%)**: as before — outcomes, sex, age and MMSE distributions, data availability, timing of
  diagnoses and medians by outcome, at each patient's first MCI visit with follow-up.
- **My patients**: the clinician's own patients from the patient store (ADNI ZIP imports and manual entries).
  Records of training participants are always left out (and counted), so this group never overlaps the training
  data. Shows source, 2-year risk band and risk distribution, sex, age, MMSE, data availability, the model each
  visit can use, and a side-by-side comparison with the training data. No outcome is shown: these patients have
  no follow-up in the app.
- Backend: `GET /api/cohort/patients`; both summaries share one set of helpers in `backend/results.py`
  (histograms, counts, data availability). Web: switch at the top of the page (`/study-cohort?view=patients`).

## Python 3.10 support

- `backend/feedback.py` used `datetime.UTC` (Python 3.11+), so on 3.10 the API did not start and the web showed
  "Cannot reach the backend API". Now `timezone.utc`.
- ZIP upload: before Python 3.11 the upload's `SpooledTemporaryFile` has no `seekable()`, which `zipfile` needs; the
  upload is now copied to a real temporary file first.
- Unexpected server errors are returned as JSON inside the CORS layer, so the browser shows the actual message
  instead of a CORS failure. Lint target and `requires-python` lowered to 3.10; all tests pass on 3.10 and 3.13.

## Python system

- `mci_risk/naming.py`: name-column detection in imported data and default names; `store.py` assigns default names
  with a persistent serial (kept on update, never reused after deletion) and lists default names in numeric order.
- `adni_import.import_zip` uses names found in the export; result reports `named`.
- `train.py --inputs-only` writes `train_inputs.csv`, `train_landmarks.csv` and `conflicts.csv` without refitting.
- Model display names moved from `ui/common.py` to `config.py` (shared with the web API).
- Two ZIP-import tests called `import_zip(..., train_ids=...)`, an argument that no longer exists; they were skipped
  without ADNI data, so the error went unnoticed. Fixed; with the data present all 98 system tests and 11 API tests pass on Python 3.10 and 3.13.

# Changes in v8

Results change: the protocol amendment of 27/11/2026 (logged in `config/protocol.json`, made after the v7 results had
been seen) widens the lambda grid, so every model and analysis was rerun. Before any change, the v7 code was rerun in
the new environment and reproduced the v7 test results exactly (difference 0), so all changes in the numbers come from
the amendment.

## Penalty (lambda) selection

- v7 chose lambda = 10, the upper end of the grid [0.1, 1, 10], in 372 of 400 choices, so the optimum could lie
  outside the grid (on the side of *stronger* penalisation; the v7 report wrongly said the grid lacked small values).
  The grid is now a half-decade log grid 0.1–1000 (`config/protocol.json`). The chosen values are 30–300, inside the
  grid.
- The inner-loop score (`cv.interval_loglik`) now uses the same per-participant weights (1/n_i) as the fitted
  likelihood; before, participants with many visits dominated the choice of lambda.
- `cv.lambda_scores` / `best_lambda` / `choose_lambda` take the grid as an argument; `run_cv` records the share of
  choices at the edges of the grid (`lambda_at_grid_edge` in `*_info.json`) and warns when it exceeds 50%.

## Confusion matrix

- `metrics.confusion` (IPCW-weighted shares of TP/FP/FN/TN) and `metrics.confusion_rates` (sensitivity, specificity,
  PPV, NPV, F1, share flagged). `summarize` reports the cells at the two risk-band cut-offs (15% and 30%) and PR-AUC, so
  every metrics file (cross-validation and test) carries them. Descriptive secondary metrics; the decision rule is
  unchanged.
- The band cut-offs are defined once (`config.BAND_THRESHOLDS`) and shared by the app bands and the confusion matrix.
- New *Confusion matrix* tab on the Model performance page: model, time frame, cut-off and data source; matrix per 100
  patients with known status, the five rates, and a table of all models at both cut-offs.

## App text

- Every chart has a caption written from the numbers it shows.
- Patient risk: one overview paragraph for the selected patient (risk, 95% range, band, cohort position, main drivers,
  warning when the range crosses a band boundary, model used). The "Risk over the next 1–3 years" curve is removed.
- "Compare all four models": an explanation for the selected patient (step with the largest change, band agreement,
  overlap of the 95% ranges). Text comes from pure functions in `mci_risk/narrative.py`, with tests.

## Data protection and packaging

- `make_release.py` / `mci_risk/release.py` build the distributable ZIP without ADNI tables or participant-level files,
  and refuse to build if any remaining CSV header or JSON key holds a participant identifier.
- The cohort comparison on the Patient risk page uses an aggregated distribution (`runs/cohort_risk.json`: quantiles
  and a 2-point histogram per model and time frame) instead of participant rows, so the app works without ADNI data.
  The Study cohort page and the ADNI-participant picker appear only when local data exist.
- `.gitignore` excludes ADNI data and participant-level outputs.

## Report

- `build_report.py` + `reportgen/`: every result number (LaTeX macro `\R{key}`), table and figure of the report is
  generated from `runs/`; the report is compiled to PDF (XeLaTeX) and DOCX (pandoc, with section, figure, table,
  equation and reference numbers taken from the PDF build).
- `train.py` records the MRI QC audit (records without an overall QC rating) used in the report.

# Changes in v7 (code review and clean-up of v6)

All results are unchanged. The refactored code was run against the v6 code on the same data and gives identical
outputs: training (all 8 files in `runs/`), all 17 cross-validation analyses, the test evaluation, bootstrap draws and
the report. The only addition to `models.json` / `secondary_models.json` is a `converged` flag per model.

## Fixes in the app

- **Manual entry is validated** (`mci_risk/manual_entry.py`). v6 accepted, without warning, entries the models were
  never trained on: earlier test results dated after the visit (a future value then shaped the trend), an MRI dated
  after the visit (negative MRI age), an MRI years older than the visit (the pipeline only uses an MRI from the
  365 days before the visit), and earlier scans at another field strength. These are now rejected with an
  explanation, as are incomplete rows, an incomplete current MRI and out-of-range values. Earlier MRI scans now have
  a field-strength column.
- **Model performance page no longer crashes** when test or report results are missing; it says which script to run.
- **Patient store** opens a short connection per operation (safe across Streamlit sessions; v6 opened a new
  connection on every rerun and never closed it) and lives in `instance/` instead of the code folder.
- v6 copied the whole training cohort into the patient table on first start but never showed it; that copy is no
  longer made, and existing copies are removed once by a migration.

## Structure

- Library code moved into the `mci_risk` package; the scripts at the root only orchestrate. v6 had training and test
  evaluation importing from the `validation.py` script; shared CV code now lives in `mci_risk/cv.py`.
- One source of configuration: `mci_risk/config.py` reads time frames, follow-up window, folds, lambda grid,
  bootstrap size and decision rule from `config/protocol.json` (moved out of the results folder). v6 hard-coded
  5 folds and repeated time frames and thresholds in several files.
- `app.py` (658 lines) split into one module per page under `mci_risk/ui/`; patient-level logic (`risk.py`) is
  separate from Streamlit and tested. The app reuses the model's prediction function instead of its own copy.
- `registry.py` split by responsibility into `store.py`, `adni_import.py` and `manual_entry.py`.
- The 17 cross-validation analyses are a declarative table (`mci_risk/analyses.py`) used by both `validation.py`
  and `report.py`, replacing an if/elif chain and a second label list.
- `Sources` answers as-of-visit queries (`demographics_at`, `clinical_at`, `mri_at`, `bsi_at`); `raw_points`
  dropped from cyclomatic complexity 29 to 7, and no function is above 17 (v6: three above 20).

## Robustness and clean code

- Optimiser status is checked for both models: the interval model raises on a hard failure and warns
  (`ConvergenceWarning`) on an early line-search stop; the Cox model warns. Each model records `converged`.
- The pandas fragmentation warning is fixed at its source instead of being silenced globally at import.
- `metrics.status` rejects an unknown imputation mode instead of silently treating it as 'R'.
- Named constants replace magic numbers (IPCW floor, days per year/month, S9 centring, hash constant, file-size
  limit); unused imports and variables removed; the field-strength label is in English like the others.
- `ruff check .` passes with the rules in `pyproject.toml`.

## Tests

- `tests/run_tests.py` (11 checks in one script) replaced by a pytest suite of 58 tests: the original regression
  checks plus unit tests of the models (synthetic data, analytic gradient), Turnbull, net benefit, the decision rule,
  folds, manual-entry validation, the patient store and migration, ZIP import, configuration consistency, and every
  app page rendered with Streamlit's AppTest (including missing results).
