"""FastAPI backend of the MCI Dementia Risk web app.

Thin HTTP layer over the Python system (`mci_risk`): the same models, input validation, ADNI import and patient store
as the Streamlit app. Routes are served under /api (and, for older clients, without the prefix).

Run from the web folder:  python -m uvicorn backend.api:app --reload --port 8000
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import uuid
from datetime import date
from functools import cache
from pathlib import Path
from typing import Any, Literal
from zipfile import BadZipFile

import pandas as pd
from fastapi import APIRouter, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import feedback, runtime

DEFAULT_CORS_ORIGINS = ("http://localhost:3000", "http://localhost:3001", "http://127.0.0.1:3000",
                        "http://127.0.0.1:3001")
MAX_UPLOAD_BYTES = 400 * 1024 * 1024
ANTI_AMYLOID = ("Risk estimates are not available for patients on anti-amyloid antibodies: these drugs cause brain "
                "volume loss unrelated to disease progression, so MRI-based estimates would be misleading.")


def _cors_origins() -> list[str]:
    configured = [o.strip().rstrip("/") for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
    return list(dict.fromkeys((*DEFAULT_CORS_ORIGINS, *configured)))


app = FastAPI(title="MCI Dementia Risk API", version="2.0.0")
log = logging.getLogger("mci_api")


@app.middleware("http")
async def json_errors(request: Request, call_next):
    """Unexpected errors become a JSON 500 *inside* the CORS layer, so the browser shows the real message
    instead of a CORS failure ("Cannot reach the backend")."""
    try:
        return await call_next(request)
    except Exception as exc:
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": f"Server error: {type(exc).__name__}: {exc}"})


# added after the error middleware, so it wraps it: every response, including errors, gets CORS headers
app.add_middleware(CORSMiddleware, allow_origins=_cors_origins(), allow_credentials=True, allow_methods=["*"],
                   allow_headers=["*"])
router = APIRouter()


# --------------------------------------------------------------------------- request bodies
class CognitivePoint(BaseModel):
    date: date
    adas13: float | None = Field(default=None, ge=0, le=85)
    faq: float | None = Field(default=None, ge=0, le=30)


class MriPoint(BaseModel):
    date: date
    hippo: float = Field(gt=0, description="Hippocampal volume L+R (mm³)")
    icv: float = Field(gt=0, description="Intracranial volume (mm³)")
    entor: float = Field(gt=0, description="Entorhinal thickness (mm)")
    field: Literal["1.5T", "3T"]


class PatientInput(BaseModel):
    name: str | None = Field(default=None, max_length=120, description="Empty: default name <No.>-<dd/mm/yyyy>")
    visit: date
    mci_years: float = Field(default=1, ge=0, le=20)
    sex: Literal["Male", "Female"]
    age: float = Field(ge=18, le=115)
    education: float = Field(default=16, ge=0, le=36)
    mmse: float = Field(ge=0, le=30)
    faq: float = Field(ge=0, le=30)
    adas13: float = Field(ge=0, le=85)
    ravlt: float = Field(ge=0, le=15)
    mri_date: date | None = None
    hv: float | None = Field(default=None, gt=0, description="Hippocampal volume L+R (mm³)")
    icv: float | None = Field(default=None, gt=0, description="Intracranial volume (mm³)")
    entor: float | None = Field(default=None, gt=0, description="Entorhinal thickness (mm)")
    field: Literal["1.5T", "3T"] = "3T"
    cog_history: list[CognitivePoint] = Field(default_factory=list)
    mri_history: list[MriPoint] = Field(default_factory=list)
    on_anti_amyloid: bool = False


class StarUpdate(BaseModel):
    starred: bool


class FeedbackInput(BaseModel):
    patient_id: str | None = None
    patient_label: str | None = None
    visit_date: str | None = None
    model_used: str | None = None
    horizon_years: int | None = None
    predicted_risk: float | None = None
    agreement: Literal["Agree", "Partially Agree", "Disagree"]
    tags: list[str] = Field(default_factory=list)
    comment: str = ""
    clinician_name: str | None = None


# --------------------------------------------------------------------------- system access
@cache
def system():
    """The system modules (imported on first use, so /health works without them)."""
    runtime.ensure_package()
    from mci_risk import adni_import, config, manual_entry, naming, partition, store

    from . import assessment, results
    return dict(assessment=assessment, results=results, adni_import=adni_import, config=config,
                manual_entry=manual_entry, naming=naming, partition=partition, store=store)


def db_path() -> Path:
    configured = os.environ.get("MCI_API_DB")
    return Path(configured).expanduser() if configured else system()["config"].DB_PATH


def patient_store():
    return system()["store"].PatientStore(db_path())


def _features(payload: PatientInput) -> dict:
    if payload.on_anti_amyloid:
        raise HTTPException(422, ANTI_AMYLOID)
    s = system()
    cog = pd.DataFrame([{"Date": p.date, "ADAS-Cog13": p.adas13, "FAQ": p.faq} for p in payload.cog_history],
                       columns=["Date", "ADAS-Cog13", "FAQ"])
    names = s["manual_entry"].MRI_HISTORY
    mri = pd.DataFrame([{names["date"]: p.date, names["hippo"]: p.hippo, names["icv"]: p.icv,
                         names["entor"]: p.entor, names["field"]: p.field} for p in payload.mri_history],
                       columns=list(names.values()))
    try:
        return s["manual_entry"].manual_features(
            runtime.resources()["prep"], visit=payload.visit, mci_years=payload.mci_years, age=payload.age,
            sex=payload.sex, education=payload.education, mmse=payload.mmse, faq=payload.faq,
            adas13=payload.adas13, ravlt=payload.ravlt, mri_date=payload.mri_date, hv=payload.hv, icv=payload.icv,
            entor=payload.entor, field=payload.field, cog_history=cog, mri_history=mri)
    except ValueError as exc:      # InvalidEntry is a ValueError
        raise HTTPException(422, str(exc)) from exc


def _source(record_id: str) -> str:
    return {"ZIP": "ADNI import", "Manual": "Manual entry"}.get(record_id.split(":", 1)[0], "Other")


def _patient(record: dict) -> dict:
    """List/detail view of a stored record (no bootstrap: fast)."""
    a = system()["assessment"]
    features = json.loads(record["features"])
    sex = features.get("sex")
    parts = record["id"].split(":")
    return dict(id=record["id"], name=record["name"], visit=record["day"], starred=bool(record["star"]),
                source=_source(record["id"]), rid=int(parts[1]) if parts[0] == "ZIP" and parts[1].isdigit() else None,
                age=a.clean(features.get("age")), sex={1.0: "Male", 2.0: "Female"}.get(sex),
                mmse=a.clean(features.get("mmse")), mri_date=features.get("mri_date"),
                risk=a.quick_risk(features))


def _get_record(patient_id: str) -> dict:
    record = patient_store().get(patient_id)
    if record is None:
        raise HTTPException(404, f"Patient {patient_id} was not found.")
    return record


# --------------------------------------------------------------------------- health and metadata
@router.get("/health")
def health() -> dict:
    try:
        ok = runtime.ensure_package() is not None
        cohort = runtime.has_training_cohort()
    except HTTPException:
        ok = cohort = False
    return {"status": "ok", "model_package": ok, "training_cohort": cohort}


@router.get("/meta")
def meta() -> dict:
    a, cfg = system()["assessment"], system()["config"]
    return dict(models=[a.model_info(c) for c in cfg.MODELS],
                horizons=[dict(days=h, label=a.HORIZON_LABEL[h]) for h in cfg.HORIZONS], primary_days=cfg.PRIMARY,
                bands=dict(lower=a.BAND_LOWER, upper=a.BAND_UPPER, labels=a.BANDS),
                training_cohort=runtime.has_training_cohort(), mri_max_age_days=cfg.MRI_MAX_AGE,
                min_trend_span_days=cfg.MIN_SPAN,
                default_name_example=system()["naming"].default_name(1))


# --------------------------------------------------------------------------- patients
@router.get("/patients")
def list_patients(q: str | None = None) -> list[dict]:
    frame = patient_store().all()
    if q and q.strip():
        needle = q.strip().casefold()
        frame = frame[frame.name.str.casefold().str.contains(needle, regex=False)
                      | frame.id.str.casefold().str.contains(needle, regex=False)]
    return [_patient(r) for r in frame.to_dict("records")]


@router.post("/predict")
def predict(payload: PatientInput, model: str | None = None) -> dict:
    """Estimate for an entered visit without saving it."""
    features = _features(payload)
    name = (payload.name or "").strip() or "New patient"
    return system()["assessment"].assess(features, name=name, visit=str(payload.visit), model=model)


@router.post("/patients")
def create_patient(payload: PatientInput) -> dict:
    """Validate, save (default name <No.>-<dd/mm/yyyy> when no name is given) and return the assessment."""
    features = _features(payload)
    a = system()["assessment"]
    if not a.applicable_models(features):
        raise HTTPException(422, "The visit lacks the core clinical inputs; nothing was saved.")
    store = patient_store()
    pid = f"Manual:{uuid.uuid4()}"
    store.upsert([system()["store"].ProfileRow(pid, (payload.name or "").strip(), str(payload.visit),
                                               json.dumps(features))])
    record = store.get(pid)
    return dict(patient=_patient(record), assessment=a.assess(features, name=record["name"], visit=record["day"]))


@router.get("/patients/{patient_id}")
def get_patient(patient_id: str, model: str | None = None) -> dict:
    record = _get_record(patient_id)
    features = json.loads(record["features"])
    return dict(patient=_patient(record),
                assessment=system()["assessment"].assess(features, name=record["name"], visit=record["day"],
                                                         model=model))


@router.patch("/patients/{patient_id}")
def set_star(patient_id: str, update: StarUpdate) -> dict:
    if not patient_store().set_star(patient_id, update.starred):
        raise HTTPException(404, f"Patient {patient_id} was not found.")
    return _patient(_get_record(patient_id))


@router.delete("/patients/{patient_id}")
def delete_patient(patient_id: str) -> dict:
    if not patient_store().delete(patient_id):
        raise HTTPException(404, f"Patient {patient_id} was not found.")
    return {"deleted": True, "id": patient_id}


@router.post("/patients/import-adni")
def import_adni(file: UploadFile = File(...)) -> dict:
    """Import each participant's latest MCI visit from an ADNI export (ZIP); training participants are skipped."""
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The ZIP file is too large.")
    s = system()
    # copy the upload to a real temporary file: before Python 3.11 the upload's SpooledTemporaryFile has no
    # seekable(), which zipfile needs
    with tempfile.TemporaryFile() as local:
        shutil.copyfileobj(file.file, local)
        file.file.close()
        local.seek(0)
        try:
            result = s["adni_import"].import_zip(patient_store(), local, runtime.resources()["prep"],
                                                 s["partition"].in_training)
        except (BadZipFile, ValueError, KeyError, OSError, UnicodeDecodeError) as exc:
            raise HTTPException(422, f"Invalid ADNI ZIP: {exc}") from exc
    return {**result, "imported_count": result["added"] + result["updated"]}


# --------------------------------------------------------------------------- ADNI training cohort (80%)
@cache
def _training_index() -> pd.DataFrame:
    """One row per training participant: latest MCI visit values, number of visits and observed outcome."""
    a = system()["assessment"]
    inputs = runtime.training_inputs()
    latest = inputs.drop_duplicates("RID", keep="last").set_index("RID")
    out = pd.DataFrame(dict(
        visits=inputs.groupby("RID").size(), first_visit=inputs.groupby("RID").t0.min().dt.date.astype(str),
        latest_visit=latest.t0.dt.date.astype(str), age=latest.age, sex=latest.sex.map({1.0: "Male", 2.0: "Female"}),
        mmse=latest.mmse, adas13=latest.adas13, hippo_adj=latest.hippo_adj,
        best_model=[(a.applicable_models(r) or [None])[-1] for r in latest.to_dict("records")]))
    lm = runtime.training_landmarks()
    if lm is not None:
        out["converted"] = lm.groupby("RID").event.max().reindex(out.index).map({1: True, 0: False})
    return out.reset_index()


@router.get("/training-cohort")
def training_cohort(q: str | None = None, page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=200),
                    outcome: Literal["all", "converted", "stable"] = "all",
                    model: Literal["any", "M0", "M1", "M2", "M3"] = "any") -> dict:
    """Training participants (the 80% of ADNI used to build the models), searchable by RID."""
    table = _training_index()
    if q and q.strip():
        table = table[table.RID.astype(str).str.contains(q.strip(), regex=False)]
    if outcome != "all" and "converted" in table:
        table = table[table.converted == (outcome == "converted")]
    if model != "any":
        table = table[table.best_model == model]
    start = (page - 1) * page_size
    clean = system()["assessment"].clean
    rows = [{k: clean(v) for k, v in r.items()} for r in table.iloc[start:start + page_size].to_dict("records")]
    full = _training_index()
    return dict(total=len(table), page=page, page_size=page_size, items=rows,
                participants=len(full), visits=int(full.visits.sum()))


@router.get("/training-cohort/{rid}")
def training_participant(rid: int, visit: str | None = None, model: str | None = None) -> dict:
    """All MCI visits of one training participant, the assessment of one visit (default: latest) and the trend."""
    a = system()["assessment"]
    visits = runtime.training_inputs()
    visits = visits[visits.RID == rid]
    if visits.empty:
        raise HTTPException(404, f"RID {rid} is not in the ADNI training data.")
    days = visits.t0.dt.date.astype(str).tolist()
    chosen = visit if visit in days else days[-1]
    row = visits.iloc[days.index(chosen)].to_dict()
    table = [dict(visit=d, best_model=(a.applicable_models(r) or [None])[-1],
                  **{k: a.clean(r.get(k)) for k in ("age", "mmse", "faq", "adas13", "ravlt_delay", "hippo_adj",
                                                     "entor", "adas13_slope", "hippo_slope", "mri_date")})
             for d, r in zip(days, visits.to_dict("records"), strict=True)]
    try:
        assessment, error = a.assess(row, name=f"RID {rid}", visit=chosen, model=model), None
    except HTTPException as exc:
        assessment, error = None, exc.detail
    summary = _training_index().set_index("RID").loc[rid].to_dict()
    return dict(rid=rid, visit=chosen, visits=table, assessment=assessment, error=error,
                participant={k: a.clean(v) for k, v in summary.items()}, trajectory=a.trajectory(visits))


# --------------------------------------------------------------------------- results
@router.get("/performance")
def get_performance() -> dict:
    try:
        return system()["results"].performance()
    except FileNotFoundError as exc:
        raise HTTPException(503, f"Model performance results are missing: {exc}") from exc


@router.get("/cohort")
def get_cohort() -> dict:
    """Study cohort: the ADNI training data (80%)."""
    return system()["results"].cohort_summary()


@router.get("/cohort/patients")
def get_patients_cohort() -> dict:
    """Study cohort: my patients (ADNI imports and manual entries; training participants excluded)."""
    return system()["results"].patients_summary(patient_store().all(), system()["partition"].in_training)


# --------------------------------------------------------------------------- clinician feedback
@router.get("/feedback")
def list_feedback() -> list[dict]:
    return feedback.list_items(db_path())


@router.post("/feedback")
def submit_feedback(payload: FeedbackInput) -> dict[str, Any]:
    if not payload.comment.strip() and payload.agreement == "Disagree":
        raise HTTPException(422, "Please describe why you disagree with the estimate.")
    return feedback.add(db_path(), payload.model_dump(mode="json"))


app.include_router(router, prefix="/api")
app.include_router(router, include_in_schema=False)     # unprefixed aliases for older clients
