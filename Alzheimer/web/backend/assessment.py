"""Risk assessment of one visit: everything the Patient risk page shows, computed with the system's own logic.

Mirrors the Streamlit page (mci_risk/ui/patient_risk.py): the recommended applicable model
(risk.default_model), risk with its 95% range for every time frame, risk band, position in the study cohort, risk
drivers, the four-model comparison on the paired set and the plain-language summary from mci_risk/narrative.py.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from fastapi import HTTPException

from .runtime import ensure_package, resources

ensure_package()

from mci_risk.config import HORIZONS, LABELS, MIN_SPAN, MODEL_INFO, MODELS, PRIMARY, SHORT  # noqa: E402
from mci_risk.model import predict  # noqa: E402
from mci_risk.narrative import (  # noqa: E402
    ModelEstimate,
    PatientResult,
    comparison_note,
    patient_summary,
    trajectory_caption,
)
from mci_risk.risk import (  # noqa: E402
    BAND_LOWER,
    BAND_UPPER,
    BANDS,
    RISK_BINS,
    applicable_models,
    contributions,
    default_model,
    estimate,
    features_frame,
    is_complete,
    mri_trend_ok,
    risk_band,
    share_below,
)

FRIENDLY = {**LABELS, "tau": "Time since MCI diagnosis"}
HORIZON_LABEL = {h: f'{round(h / 365)} year{"s" if round(h / 365) > 1 else ""}' for h in HORIZONS}
TOP_DRIVERS = 8
# values shown for a visit (feature key, label, unit)
VALUE_FIELDS = [
    ("age", "Age", "years"), ("sex", "Sex", ""), ("education", "Education", "years"),
    ("tau", "Time since MCI diagnosis", "years"), ("mmse", "MMSE", "/ 30"), ("faq", "FAQ", "/ 30"),
    ("adas13", "ADAS-Cog13", "/ 85"), ("ravlt_delay", "Delayed word recall (RAVLT)", "/ 15"),
    ("hippo_adj", "Hippocampal volume (head-size adjusted)", "mm³"), ("entor", "Entorhinal thickness", "mm"),
    ("field3t", "MRI field strength", ""), ("adas13_slope", "ADAS-Cog13 change", "points/year"),
    ("faq_slope", "FAQ change", "points/year"), ("hippo_slope", "Hippocampal volume change", "mm³/year"),
    ("entor_slope", "Entorhinal thickness change", "mm/year"),
]
PROVENANCE = ["mri_date", "mri_from", "mri_span_days", "mri_age_days", "scanner", "mmse_date", "adas13_date",
              "adas13_from", "faq_from"]


def clean(value: Any) -> Any:
    """JSON-safe scalar: NaN/NaT -> None, numpy -> Python, timestamps -> ISO day."""
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp | np.datetime64):
        return str(pd.Timestamp(value).date())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _pct(p: float | None) -> float | None:
    return None if p is None else round(float(p), 6)


def model_info(code: str) -> dict:
    name, description = MODEL_INFO[code]
    return dict(code=code, name=name, short=SHORT[code], description=description,
                persons_train=resources()["available"][code].get("persons_train"))


def unavailable_reasons(row: dict) -> dict[str, str]:
    """Why each richer model cannot be used for this visit."""
    reasons = {}
    if not is_complete(row, "M1"):
        reasons["M1"] = "Needs an MRI (hippocampal and intracranial volume, entorhinal thickness) from the year " \
                        "before the visit."
    if not is_complete(row, "M2"):
        reasons["M2"] = reasons.get("M1") or "Needs earlier ADAS-Cog13 and FAQ scores at least " \
                                             f"{MIN_SPAN} days before the visit (cognitive trend)."
    if not is_complete(row, "M3") or not mri_trend_ok(row):
        reasons["M3"] = reasons.get("M2") or f"Needs repeat MRI scans spanning at least {MIN_SPAN} days on the " \
                                             "same scanner type (atrophy trend)."
    return reasons


def _estimates(model: dict, draws: list, row: dict) -> list[dict]:
    risk, low, high = estimate(model, draws, row, HORIZONS)
    return [dict(days=h, years=round(h / 365), label=HORIZON_LABEL[h], risk=_pct(risk[i]),
                 low=_pct(low[i]) if low is not None else None, high=_pct(high[i]) if high is not None else None,
                 band=risk_band(float(risk[i])), band_label=BANDS[risk_band(float(risk[i]))])
            for i, h in enumerate(HORIZONS)]


def _cohort(code: str, horizons: list[dict]) -> None:
    """Add the study-cohort position (aggregated distribution, no participant rows) to each horizon."""
    dist = resources()["cohort"].get(code, {})
    for item in horizons:
        d = dist.get(str(item["days"]))
        if d:
            item["cohort"] = dict(n=d["n"], share_below=round(share_below(d, item["risk"]), 4), counts=d["counts"],
                                  bin_width=float(RISK_BINS[1] - RISK_BINS[0]))


def _drivers(contrib: pd.Series) -> list[dict]:
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:TOP_DRIVERS])
    total = float(top.abs().sum()) or 1.0
    return [dict(feature=k, label=FRIENDLY.get(k, k).split(" (")[0], effect=round(float(v), 4),
                 share=round(abs(float(v)) / total, 4), direction="raises" if v > 0 else "lowers")
            for k, v in top.items()]


def _comparison(row: dict) -> dict | None:
    """Four models on the paired set at the primary time frame (only when all four apply, as in Streamlit)."""
    if not (is_complete(row, "M3") and mri_trend_ok(row)):
        return None
    res, items = resources(), []
    for code in MODELS:
        risk, low, high = estimate(res["paired"][code], res["boot_paired"].get(code, []), row, [PRIMARY])
        r = float(risk[0])
        items.append(ModelEstimate(MODEL_INFO[code][0], r, float(low[0]) if low is not None else r,
                                   float(high[0]) if high is not None else r, risk_band(r)))
    return dict(horizon_days=PRIMARY, note=comparison_note(items, BANDS),
                models=[dict(code=c, name=e.label, short=SHORT[c], risk=_pct(e.risk), low=_pct(e.low),
                             high=_pct(e.high), band=e.band) for c, e in zip(MODELS, items, strict=True)])


def visit_values(row: dict) -> dict:
    values = []
    for key, label, unit in VALUE_FIELDS:
        v = clean(row.get(key))
        if key == "sex" and v is not None:
            v = {1.0: "Male", 2.0: "Female"}.get(float(v), v)
        elif key == "field3t" and v is not None:
            v = "3T" if float(v) == 1 else "1.5T"
        values.append(dict(key=key, label=label, unit=unit, value=v))
    return dict(values=values, provenance={k: clean(row.get(k)) for k in PROVENANCE})


def assess(row: dict, *, name: str, visit: str, model: str | None = None) -> dict:
    """Full assessment of one visit. `model` picks an applicable model (default: risk.default_model, i.e. the most
    complete one except that M2 replaces M3)."""
    usable = applicable_models(row)
    if not usable:
        raise HTTPException(422, "This visit lacks the core clinical inputs (age, sex, education, MMSE, FAQ, "
                                 "ADAS-Cog13, delayed recall, time since MCI diagnosis); no estimate is possible.")
    code = model if model in usable else default_model(usable)
    res = resources()
    fitted = res["available"][code]
    per_model = {c: _estimates(res["available"][c], res["boot_available"].get(c, []), row) for c in usable}
    horizons = per_model[code]
    _cohort(code, horizons)
    contrib = contributions(fitted, row)
    primary = next(h for h in horizons if h["days"] == PRIMARY)
    summary = patient_summary(
        PatientResult(name=name, visit=visit, model_label=MODEL_INFO[code][0], horizon_label=primary["label"],
                      risk=primary["risk"], low=primary["low"], high=primary["high"], band=primary["band"],
                      band_label=primary["band_label"], share_below=(primary.get("cohort") or {}).get("share_below")),
        contrib, FRIENDLY, BAND_LOWER, BAND_UPPER)
    return dict(
        name=name, visit=visit, model=model_info(code), best_model=default_model(usable),
        most_complete_model=usable[-1],
        applicable_models=[model_info(c) for c in usable], unavailable=unavailable_reasons(row),
        horizons=horizons, primary_days=PRIMARY,
        by_model={c: [dict(days=h["days"], risk=h["risk"], low=h["low"], high=h["high"], band=h["band"])
                      for h in v] for c, v in per_model.items()},
        bands=dict(lower=BAND_LOWER, upper=BAND_UPPER, labels=BANDS),
        drivers=_drivers(contrib), summary=summary, comparison=_comparison(row), **visit_values(row))


def quick_risk(row: dict) -> dict | None:
    """Default model's point estimate at the primary time frame (fast: no bootstrap), for patient lists."""
    usable = applicable_models(row)
    if not usable:
        return None
    code = default_model(usable)
    model = resources()["available"][code]
    p = float(predict(model, features_frame(row, model["columns"]), PRIMARY)[0])
    return dict(model=code, horizon_days=PRIMARY, risk=_pct(p), band=risk_band(p), band_label=BANDS[risk_band(p)])


def trajectory(visits: pd.DataFrame) -> dict | None:
    """Clinical-model (M0) risk at each MCI visit of a training participant, every time frame."""
    rows = [r for r in visits.to_dict("records") if is_complete(r, "M0")]
    if len(rows) < 2:
        return None
    frame, m0 = pd.DataFrame(rows), resources()["available"]["M0"]
    risks = {h: predict(m0, frame, h) for h in HORIZONS}
    points = [dict(visit=clean(r["t0"]), **{str(h): _pct(risks[h][i]) for h in HORIZONS}) for i, r in enumerate(rows)]
    return dict(points=points, caption=trajectory_caption(list(risks[PRIMARY]), HORIZON_LABEL[PRIMARY]))
