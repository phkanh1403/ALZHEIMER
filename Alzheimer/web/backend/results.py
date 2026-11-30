"""Model performance and study-cohort summaries, read from the system's result files (runs/).

Same sources and definitions as the Streamlit pages (mci_risk/ui/performance.py and cohort.py):
cross-validation metrics of the available-data models (runs/cv/SEC_*), held-out test AUC (test_coverage.csv),
calibration in 10 risk groups on the held-out test set (test_calibration.csv), decision curve (cv/main_metrics.csv),
IPCW-weighted confusion matrices and the repeat-MRI verdict (summary.json, sensitivity_summary.csv).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from mci_risk.config import (
    BAND_THRESHOLDS,
    CV_FOLDS,
    CV_REPEATS,
    DAYS_PER_MONTH,
    DELTA_AUC,
    HORIZONS,
    MODELS,
    NB_MARGIN,
    PRIMARY,
    THRESHOLDS,
    WINDOW,
)
from mci_risk.metrics import CELLS, cm_key, confusion_rates, nb_key

from .assessment import HORIZON_LABEL, clean, model_info, quick_risk
from .runtime import has_training_cohort, run_csv, run_json, training_inputs, training_landmarks


def _f(v) -> float | None:
    return clean(float(v)) if v is not None and pd.notna(v) else None


def _rows() -> list[dict]:
    test = run_csv("test_coverage.csv")
    rows = []
    for code in MODELS:
        cv = run_csv(f"cv/SEC_{code}_metrics.csv")
        if cv is None:
            continue
        persons = run_json(f"cv/SEC_{code}_info.json").get("persons")
        for _, r in cv[cv.scope == "random"].iterrows():
            t = test[(test.model == code) & (test.h == r.h) & (test.scope == "random")] if test is not None else None
            t = t.iloc[0] if t is not None and len(t) else None
            rows.append(dict(
                code=code, h=int(r.h), label=HORIZON_LABEL[int(r.h)], auc_cv=_f(r.auc), ipa=_f(r.ipa),
                nb=_f(r.nb_core), brier=_f(r.brier), pred_obs=_f(1 / r.oe_turnbull) if r.oe_turnbull else None,
                cal_slope=_f(r.get("cal_slope_turnbull")), persons=persons,
                auc_test=_f(t.auc) if t is not None else None,
                persons_test=int(t.persons) if t is not None else None,
            ))
    return rows


def _calibration() -> dict:
    cal = run_csv("test_calibration.csv")
    if cal is None:
        return {}
    return {str(h): {m: [dict(group=int(r.group), predicted=_f(r.predicted), observed=_f(r.observed_turnbull))
                         for r in g.sort_values("predicted").itertuples()]
                     for m, g in frame.groupby("model")}
            for h, frame in cal.groupby("h")}


def _decision_curve() -> dict:
    main = run_csv("cv/main_metrics.csv")
    if main is None:
        return {}
    out = {}
    for h, m in main[main.scope == "random"].groupby("h"):
        observed = float(m.observed_ipcw.iloc[0])
        points = []
        for t in THRESHOLDS:
            point = dict(threshold=round(t * 100), treat_all=round((observed - (1 - observed) * t / (1 - t)) * 100, 3),
                         treat_none=0.0)
            point.update({r.model: round(float(r[nb_key(t)]) * 100, 3) for _, r in m.iterrows()})
            points.append(point)
        out[str(int(h))] = points
    return out


def _confusion() -> dict:
    sources = {"cv": pd.concat([f for f in (run_csv(f"cv/SEC_{m}_metrics.csv") for m in MODELS) if f is not None],
                               ignore_index=True),
               "test": run_csv("test_coverage.csv")}
    out = {}
    for key, table in sources.items():
        if table is None or cm_key("tp", BAND_THRESHOLDS[0]) not in table:
            continue
        items = []
        for _, r in table[table.scope == "random"].iterrows():
            for t in BAND_THRESHOLDS:
                cells = {c: float(r[cm_key(c, t)]) for c in CELLS}
                items.append(dict(model=r.model, h=int(r.h), cutoff=t, cells={k: _f(v) for k, v in cells.items()},
                                  rates={k: _f(v) for k, v in confusion_rates(**cells).items()}))
        out[key] = items
    return out


def _repeat_mri() -> dict:
    try:
        summary = run_json("summary.json")
    except Exception:
        summary = {}
    sens = run_csv("sensitivity_summary.csv")
    return dict(overall=summary.get("overall"), test_note=summary.get("test_note"), tiers=summary.get("tiers", {}),
                margin_auc=DELTA_AUC, margin_nb=NB_MARGIN,
                sensitivity=[] if sens is None else [
                    dict(analysis=r.analysis, comparison=r.comparison, d_auc=_f(r.d_auc), lo=_f(r.auc_lo),
                         hi=_f(r.auc_hi), rule=r.rule) for r in sens.itertuples()])


def performance() -> dict:
    rows = _rows()
    if not rows:
        raise FileNotFoundError("cross-validation results (runs/cv/SEC_*) are missing: run validation.py")
    best = next(r for r in rows if r["code"] == "M3" and r["h"] == PRIMARY)
    return dict(
        models=[model_info(c) for c in MODELS], horizons=[dict(days=h, label=HORIZON_LABEL[h]) for h in HORIZONS],
        primary_days=PRIMARY, cv=dict(folds=CV_FOLDS, repeats=CV_REPEATS), band_thresholds=list(BAND_THRESHOLDS),
        summary=dict(auc_cv=best["auc_cv"], auc_test=best["auc_test"], pred_obs=best["pred_obs"],
                     training_patients=max(r["persons"] or 0 for r in rows)),
        rows=rows, calibration=_calibration(), decision_curve=_decision_curve(), confusion=_confusion(),
        repeat_mri=_repeat_mri(),
    )


# --------------------------------------------------------------------------- study cohort
AGE_BINS = ([0, 60, 65, 70, 75, 80, 85, 200], ["<60", "60–64", "65–69", "70–74", "75–79", "80–84", "85+"])
MMSE_BINS = ([0, 21, 24, 27, 29, 31], ["≤20", "21–23", "24–26", "27–28", "29–30"])
RISK_BINS = ([i / 10 for i in range(11)], [f"{i * 10}–{i * 10 + 10}" for i in range(10)])
SEX = {1.0: "Male", 2.0: "Female"}
# inputs whose presence decides which model a visit can use
AVAILABILITY = [("MMSE", "mmse"), ("ADAS-Cog13", "adas13"), ("FAQ", "faq"), ("MRI within a year", "hippo_adj"),
                ("Cognitive trend", "adas13_slope"), ("MRI atrophy trend", "hippo_slope")]


def _histogram(values: pd.Series, bins: tuple[list[float], list[str]]) -> list[dict]:
    edges, labels = bins
    clipped = values.dropna().clip(upper=edges[-1] - 1e-9)
    counts = pd.cut(clipped, edges, labels=labels, right=False).value_counts().reindex(labels, fill_value=0)
    return [dict(bin=k, count=int(v)) for k, v in counts.items()]


def _counts(values: pd.Series) -> list[dict]:
    return [dict(label=str(k), count=int(v)) for k, v in values.value_counts().items()]


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    """A numeric column, all-missing when the frame does not have it."""
    return pd.to_numeric(frame[name], errors="coerce") if name in frame else pd.Series(np.nan, index=frame.index)


def _profile(frame: pd.DataFrame) -> dict:
    """Summaries shared by both cohorts: distributions, sex, medians and data availability."""
    age, mmse, hippo = _column(frame, "age"), _column(frame, "mmse"), _column(frame, "hippo_adj")
    return dict(
        median_age=_f(age.median()), median_mmse=_f(mmse.median()), mean_hippo=_f(hippo.mean()),
        sex=_counts(_column(frame, "sex").map(SEX).dropna()),
        age=_histogram(age, AGE_BINS), mmse=_histogram(mmse, MMSE_BINS),
        completeness={label: float(_column(frame, col).notna().mean()) if len(frame) else 0.0
                      for label, col in AVAILABILITY},
    )


def cohort_summary() -> dict:
    """Training cohort (80% of participants) at each patient's first MCI visit, as in the Streamlit page."""
    if not has_training_cohort() or training_landmarks() is None:
        return dict(available=False)
    inputs, lm = training_inputs(), training_landmarks()
    longest = max(HORIZONS)
    first = lm.sort_values("t0").drop_duplicates("RID").copy()
    first["outcome"] = np.where(first.R <= longest, "Diagnosed with dementia",
                                np.where(first.L >= longest, "Dementia-free", f"Follow-up < {HORIZON_LABEL[longest]}"))
    events = lm[np.isfinite(lm.R) & (lm.R <= WINDOW)]
    timing = (events.R / DAYS_PER_MONTH // 3 * 3).astype(int).value_counts().sort_index()
    conflicts = run_csv("conflicts.csv")
    by_outcome = first.groupby("outcome")[["age", "mmse", "hippo_adj"]].median()
    return dict(
        available=True, **_profile(first),
        participants=int(inputs.RID.nunique()), mci_visits=len(inputs), labelled_visits=len(lm),
        patients_labelled=int(first.RID.nunique()), converted=int(lm.groupby("RID").event.max().sum()),
        longest_label=HORIZON_LABEL[longest], outcome=_counts(first.outcome),
        medians_by_outcome={k: {c: _f(v) for c, v in r.items()} for k, r in by_outcome.iterrows()},
        diagnosis_timing=[dict(month=int(k), count=int(v)) for k, v in timing.items()],
        quality_checks=0 if conflicts is None else len(conflicts),
    )


def patients_summary(records: pd.DataFrame, in_training) -> dict:
    """The clinician's own patients (ADNI imports and manual entries) from the patient store.

    Records of training participants (possible in stores filled by older versions) are left out, so this cohort
    never overlaps the training data. Risk: 2-year estimate of each visit's most complete model.
    """
    source = records.id.str.split(":").str[0].map({"ZIP": "ADNI import", "Manual": "Manual entry"}).fillna("Other")
    rid = pd.to_numeric(records.id.str.split(":").str[1].where(source == "ADNI import"), errors="coerce")
    training = rid.map(lambda r: pd.notna(r) and in_training(int(r))).astype(bool)
    kept = records[~training]
    features = pd.DataFrame([json.loads(f) for f in kept.features], index=kept.index)
    risks = [quick_risk(r) for r in features.to_dict("records")]
    risk = pd.Series([r["risk"] if r else np.nan for r in risks], index=kept.index)
    band = pd.Series([r["band_label"] if r else "No estimate" for r in risks], index=kept.index)
    model = pd.Series([r["model"] if r else "None" for r in risks], index=kept.index)
    visits = pd.to_datetime(kept.day, errors="coerce")
    return dict(
        available=len(kept) > 0, **_profile(features),
        patients=len(kept), excluded_training=int(training.sum()),
        with_estimate=int(risk.notna().sum()), median_risk=_f(risk.median()),
        source=_counts(source[~training]), risk_band=_counts(band),
        models=[dict(label=m, count=int((model == m).sum())) for m in [*MODELS, "None"] if (model == m).any()],
        risk=_histogram(risk, RISK_BINS),
        first_visit=str(visits.min().date()) if visits.notna().any() else None,
        latest_visit=str(visits.max().date()) if visits.notna().any() else None,
    )
