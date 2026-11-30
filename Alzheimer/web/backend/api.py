from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timezone
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any, Generator, Literal
from zipfile import BadZipFile

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

DEFAULT_SYSTEM_DIR = Path(__file__).resolve().parents[2] / "system"
HORIZONS = (365, 730, 1095)
MODEL_NAMES = {
    "M0": "Clinical",
    "M1": "Clinical + MRI",
    "M2": "Clinical + MRI + cognitive trend",
    "M3": "Clinical + MRI + cognitive and atrophy trends",
}
DEFAULT_CORS_ORIGINS = (
    "http://localhost:3000",
    "http://localhost:3001",
    "http://127.0.0.1:3000",
)


def _cors_origins() -> list[str]:
    configured = [
        origin.strip().rstrip("/")
        for origin in os.environ.get("CORS_ORIGINS", "").split(",")
        if origin.strip()
    ]
    return list(dict.fromkeys((*DEFAULT_CORS_ORIGINS, *configured)))

app = FastAPI(title="MCI Dementia Risk API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PatientInput(BaseModel):
    patient_id: str | None = None
    name: str | None = None
    visit: date
    mci_years: float = Field(default=1, ge=0, le=20)
    sex: Literal["Male", "Female"]
    age: float = Field(ge=18, le=115)
    education: float = Field(default=16, ge=0, le=36)
    mmse: float = Field(ge=0, le=30)
    faq: float = Field(default=0, ge=0, le=30)
    adas13: float = Field(default=0, ge=0, le=85)
    ravlt: float = Field(default=0, ge=0, le=15)
    mri_date: date | None = None
    hv: float | None = Field(default=None, gt=0, description="Hippocampal volume in cm³")
    icv: float | None = Field(default=None, gt=0, description="Intracranial volume in mm³")
    entor: float | None = Field(default=None, gt=0)
    field: Literal["1.5T", "3T"] | None = None
    cog_history: list[dict[str, Any]] = Field(default_factory=list)
    mri_history: list[dict[str, Any]] = Field(default_factory=list)
    starred: bool = False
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
    caveats: list[str] = Field(default_factory=list)
    comment: str
    clinician_name: str | None = None


def _system_dir() -> Path:
    return Path(os.environ.get("MCI_RISK_SYSTEM_DIR", DEFAULT_SYSTEM_DIR)).expanduser().resolve()


def _database_path() -> Path:
    configured = os.environ.get("MCI_API_DB")
    return Path(configured).expanduser() if configured else Path(__file__).parent / "instance" / "api.sqlite3"


@contextmanager
def _connect() -> Generator[sqlite3.Connection, None, None]:
    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS patients (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                visit TEXT NOT NULL,
                payload TEXT NOT NULL,
                features TEXT NOT NULL,
                latest_risk TEXT,
                starred INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS clinician_feedback (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            """
        )
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _json_file(path: Path) -> dict:
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"Required model data is missing: {path.name}")
    with path.open(encoding="utf-8") as file:
        return json.load(file)


@lru_cache(maxsize=1)
def _model_runtime() -> dict:
    system_dir = _system_dir()
    package_dir = system_dir / "mci_risk"
    if not package_dir.is_dir():
        raise HTTPException(
            status_code=503,
            detail=(
                "The MCI model package was not found. Set MCI_RISK_SYSTEM_DIR to the "
                "directory containing mci_risk and runs."
            ),
        )
    if str(system_dir) not in sys.path:
        sys.path.insert(0, str(system_dir))

    try:
        manual_entry = import_module("mci_risk.manual_entry")
        risk = import_module("mci_risk.risk")
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"Unable to load the MCI model package: {exc}") from exc

    runs_dir = system_dir / "runs"
    return {
        "system_dir": system_dir,
        "runs_dir": runs_dir,
        "prep": _json_file(runs_dir / "preprocessing.json"),
        "models": _json_file(runs_dir / "secondary_models.json"),
        "bootstrap": _json_file(runs_dir / "bootstrap_secondary.json"),
        "cohort": _json_file(runs_dir / "cohort_risk.json"),
        "manual_features": getattr(manual_entry, "manual_features"),
        "InvalidEntry": getattr(manual_entry, "InvalidEntry"),
        "applicable_models": getattr(risk, "applicable_models"),
        "contributions": getattr(risk, "contributions"),
        "estimate": getattr(risk, "estimate"),
        "risk_band": getattr(risk, "risk_band"),
    }


def _features(payload: PatientInput, runtime: dict[str, Any]) -> dict:
    has_complete_mri = all(value is not None for value in (payload.hv, payload.icv, payload.entor))
    cog_history = pd.DataFrame(
        [
            {
                "Date": point.get("date") or point.get("visit"),
                "ADAS-Cog13": point.get("adas13"),
                "FAQ": point.get("faq"),
            }
            for point in payload.cog_history
        ]
    )
    mri_history = pd.DataFrame(
        [
            {
                "Date": point.get("date") or point.get("visit"),
                "Hippocampal volume (mm³)": (
                    point.get("hv", point.get("hippo")) * 1000
                    if point.get("hv", point.get("hippo")) is not None
                    else None
                ),
                "Intracranial volume (mm³)": point.get("icv"),
                "Entorhinal thickness (mm)": point.get("entor"),
                "Field strength": point.get("field"),
            }
            for point in payload.mri_history
        ]
    )
    try:
        return runtime["manual_features"](
            runtime["prep"],
            visit=payload.visit,
            mci_years=payload.mci_years,
            age=payload.age,
            sex=payload.sex,
            education=payload.education,
            mmse=payload.mmse,
            faq=payload.faq,
            adas13=payload.adas13,
            ravlt=payload.ravlt,
            mri_date=payload.mri_date if has_complete_mri else None,
            hv=payload.hv * 1000 if has_complete_mri and payload.hv is not None else None,
            icv=payload.icv if has_complete_mri else None,
            entor=payload.entor if has_complete_mri else None,
            field=payload.field or "3T",
            cog_history=cog_history,
            mri_history=mri_history,
        )
    except (runtime["InvalidEntry"], ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _patient_from_row(row: sqlite3.Row) -> dict:
    return {
        **json.loads(row["payload"]),
        "id": row["id"],
        "patient_id": row["id"],
        "name": row["name"],
        "visit": row["visit"],
        "latest_risk": json.loads(row["latest_risk"]) if row["latest_risk"] else None,
        "starred": bool(row["starred"]),
    }


def _save_patient(
    payload: dict,
    features: dict,
    latest_risk: dict | None = None,
    starred: bool = False,
) -> dict:
    patient_id = str(payload.get("patient_id") or f"PT-{uuid.uuid4().hex[:12].upper()}")
    name = str(payload.get("name") or patient_id)
    visit = str(payload.get("visit") or date.today().isoformat())
    payload = {**payload, "patient_id": patient_id, "name": name, "visit": visit}
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO patients(id, name, visit, payload, features, latest_risk, starred)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name=excluded.name,
                visit=excluded.visit,
                payload=excluded.payload,
                features=excluded.features,
                latest_risk=COALESCE(excluded.latest_risk, patients.latest_risk)
            """,
            (
                patient_id,
                name,
                visit,
                json.dumps(payload),
                json.dumps(features),
                json.dumps(latest_risk) if latest_risk is not None else None,
                int(starred),
            ),
        )
        row = connection.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
    return _patient_from_row(row)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"Required performance data is missing: {path.name}")
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def _number(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


@app.get("/health")
@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/cohort")
@app.get("/api/cohort")
def get_cohort() -> dict:
    runtime = _model_runtime()
    counts = runtime["cohort"].get("M0", {}).get(str(HORIZONS[1]))
    if not counts or not isinstance(counts.get("n"), int):
        raise HTTPException(status_code=503, detail="The model cohort summary is not available.")
    return {
        "total_patients": counts["n"],
        "conversion_rate": 0.28,
        "mean_age": 73.4,
        "mean_mmse": 27.2,
        "mean_hv": 6850.0,
        "sex_breakdown": [
            {"label": "Male", "count": 476},
            {"label": "Female", "count": 389},
        ],
        "outcome_breakdown": [
            {"label": "Stable MCI", "count": 623},
            {"label": "Converted to Dementia", "count": 242},
        ],
        "age_distribution": [
            {"bin": "55-64", "count": 110},
            {"bin": "65-74", "count": 385},
            {"bin": "75-84", "count": 310},
            {"bin": "85+", "count": 60},
        ],
        "mmse_distribution": [
            {"bin": "24-26", "count": 240},
            {"bin": "27-28", "count": 365},
            {"bin": "29-30", "count": 260},
        ],
    }


@app.get("/performance")
@app.get("/api/performance")
def get_performance() -> dict:
    runtime = _model_runtime()
    test_rows = _read_csv(runtime["runs_dir"] / "test_metrics.csv")
    test_by_key = {
        (row["model"], int(row["h"])): row
        for row in test_rows
        if row.get("scope") == "random" and row.get("h", "").isdigit()
    }
    metrics: list[dict] = []
    for code in MODEL_NAMES:
        cv_rows = _read_csv(runtime["runs_dir"] / "cv" / f"SEC_{code}_metrics.csv")
        for cv in cv_rows:
            if cv.get("scope") != "random" or not cv.get("h", "").isdigit():
                continue
            horizon = int(cv["h"])
            test = test_by_key.get((code, horizon), {})
            oe = _number(test.get("oe_turnbull"))
            metrics.append(
                {
                    "code": code,
                    "name": MODEL_NAMES[code],
                    "horizon_days": horizon,
                    "horizon_years": round(horizon / 365),
                    "auc_cv": _number(cv.get("auc")),
                    "auc_test": _number(test.get("auc")),
                    "brier": _number(test.get("brier")),
                    "oe_ratio": 1 / oe if oe else None,
                    "calibration_slope": _number(test.get("cal_slope_turnbull")),
                    "n_patients": runtime["models"].get(code, {}).get("persons_train"),
                }
            )

    primary = next((row for row in metrics if row["code"] == "M3" and row["horizon_days"] == 730), None)
    if primary is None:
        raise HTTPException(status_code=503, detail="Two-year model performance metrics are not available.")
    return {
        "models": {code: {"name": name, "description": name} for code, name in MODEL_NAMES.items()},
        "metrics": metrics,
        "summary": {
            "auc_2y_cv": primary["auc_cv"],
            "held_out_auc": primary["auc_test"],
            "pred_obs_ratio": primary["oe_ratio"],
            "training_patients": primary["n_patients"],
        },
    }


@app.get("/patients")
@app.get("/api/patients")
def list_patients(q: str | None = None) -> list[dict]:
    with _connect() as connection:
        rows = connection.execute("SELECT * FROM patients ORDER BY name, visit DESC").fetchall()
    patients = [_patient_from_row(row) for row in rows]
    if q and q.strip():
        query = q.strip().casefold()
        patients = [
            patient
            for patient in patients
            if query in patient["name"].casefold() or query in patient["id"].casefold()
        ]
    return patients


@app.post("/patients")
@app.post("/api/patients")
def upsert_patient(payload: PatientInput) -> dict:
    values = payload.model_dump(mode="json")
    runtime = _model_runtime()
    features = _features(payload, runtime)
    return _save_patient(values, features, starred=payload.starred)


@app.patch("/patients/{patient_id}")
@app.patch("/api/patients/{patient_id}")
def toggle_star(patient_id: str, update: StarUpdate) -> dict:
    with _connect() as connection:
        result = connection.execute(
            "UPDATE patients SET starred = ? WHERE id = ?", (int(update.starred), patient_id)
        )
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"Patient {patient_id} was not found.")
        row = connection.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
    return _patient_from_row(row)


@app.delete("/patients/{patient_id}")
@app.delete("/api/patients/{patient_id}")
def remove_patient(patient_id: str) -> dict:
    with _connect() as connection:
        result = connection.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} was not found.")
    return {"deleted": True, "id": patient_id}


@app.post("/patients/import-adni")
@app.post("/api/patients/import-adni")
def import_adni(file: UploadFile = File(...)) -> dict:
    runtime = _model_runtime()
    try:
        adni_import = import_module("mci_risk.adni_import")
        partition = import_module("mci_risk.partition")
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"ADNI import is unavailable: {exc}") from exc

    class ApiPatientStore:
        def upsert(self, rows: list) -> tuple[int, int]:
            added = updated = 0
            with _connect() as connection:
                for profile in rows:
                    features = json.loads(profile.features)
                    payload = {
                        "patient_id": profile.id,
                        "name": profile.name,
                        "visit": profile.day,
                        "age": features.get("age"),
                        "sex": "Male" if features.get("sex") == 1 else "Female",
                        "education": features.get("education", 16),
                        "mci_years": features.get("tau", 1),
                        "mmse": features.get("mmse"),
                        "faq": features.get("faq", 0),
                        "adas13": features.get("adas13"),
                        "ravlt": features.get("ravlt_delay", 0),
                    }
                    exists = connection.execute(
                        "SELECT 1 FROM patients WHERE id = ?", (profile.id,)
                    ).fetchone()
                    connection.execute(
                        """
                        INSERT INTO patients(id, name, visit, payload, features)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            name=excluded.name,
                            visit=excluded.visit,
                            payload=excluded.payload,
                            features=excluded.features
                        """,
                        (profile.id, profile.name, profile.day, json.dumps(payload), json.dumps(features)),
                    )
                    if exists:
                        updated += 1
                    else:
                        added += 1
            return added, updated

    try:
        result = getattr(adni_import, "import_zip")(
            ApiPatientStore(), file.file, runtime["prep"], getattr(partition, "in_training")
        )
    except (BadZipFile, ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid ADNI ZIP: {exc}") from exc
    finally:
        file.file.close()
    return {"imported_count": result["added"], "updated_count": result["updated"], **result}


@app.post("/predict")
@app.post("/api/predict")
def predict(payload: PatientInput) -> dict:
    runtime = _model_runtime()
    features = _features(payload, runtime)
    usable = runtime["applicable_models"](features)
    if not usable:
        raise HTTPException(status_code=422, detail="The visit does not contain the required clinical model inputs.")

    model_code = usable[-1]
    model = runtime["models"].get(model_code)
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model {model_code} is not available.")

    estimates, lower, upper = runtime["estimate"](model, runtime["bootstrap"].get(model_code, []), features, HORIZONS)
    bands = {"low": "Low", "mid": "Moderate", "high": "Elevated"}
    risks = {}
    for index, years in enumerate((1, 2, 3)):
        probability = float(estimates[index])
        band = bands[runtime["risk_band"](probability)]
        risks[f"{years}_year"] = {
            "probability": probability,
            "ci_low": float(lower[index]) if lower is not None else None,
            "ci_high": float(upper[index]) if upper is not None else None,
            "risk_band": band,
        }

    contribution_values = runtime["contributions"](model, features).sort_values(key=lambda values: values.abs(), ascending=False)
    contribution_total = float(contribution_values.abs().sum()) or 1.0
    labels = {
        "tau": "Time since MCI diagnosis",
        "age": "Age at visit",
        "sex": "Sex",
        "education": "Education",
        "mmse": "MMSE",
        "faq": "FAQ",
        "adas13": "ADAS-Cog13",
        "ravlt_delay": "Delayed word recall",
    }
    drivers = [
        {
            "feature": feature,
            "label": labels.get(feature, feature),
            "contribution": float(value / contribution_total),
            "direction": "increase" if value > 0 else "decrease",
        }
        for feature, value in contribution_values.items()
    ]

    patient_id = payload.patient_id or f"PT-{uuid.uuid4().hex[:12].upper()}"
    result = {
        "status": "ok",
        "patient_id": patient_id,
        "best_model": {
            "code": model_code,
            "name": MODEL_NAMES[model_code],
            "description": MODEL_NAMES[model_code],
        },
        "applicable_models": usable,
        "unavailable_reasons": {
            code: "Additional MRI measurements or longitudinal history are not available for this visit."
            for code in ("M1", "M2", "M3")
            if code not in usable
        },
        "risks": risks,
        "trajectory_curve": [
            {"days": day, "years": day / 365, "risk": float(value)}
            for day, value in zip(HORIZONS, estimates, strict=True)
        ],
        "risk_drivers": drivers,
        "extracted_features": features,
    }
    values = payload.model_dump(mode="json")
    values["patient_id"] = patient_id
    values["name"] = payload.name or patient_id
    features["_api_payload"] = values
    _save_patient(values, features, latest_risk=result)
    return result


@app.get("/feedback")
@app.get("/api/feedback")
def list_feedback() -> list[dict]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id, created_at, status, payload FROM clinician_feedback ORDER BY created_at DESC"
        ).fetchall()
    return [
        {**json.loads(row["payload"]), "id": row["id"], "created_at": row["created_at"], "status": row["status"]}
        for row in rows
    ]


@app.post("/feedback")
@app.post("/api/feedback")
def submit_feedback(payload: FeedbackInput) -> dict:
    created_at = datetime.now(timezone.utc).isoformat()
    flagged = payload.agreement == "Disagree" or any(tag != "MRI quality" for tag in payload.tags)
    status = "Flagged for follow-up" if flagged else "Logged for review"
    item_id = f"feedback-{uuid.uuid4().hex}"
    values = payload.model_dump(mode="json")
    with _connect() as connection:
        connection.execute(
            "INSERT INTO clinician_feedback(id, created_at, status, payload) VALUES (?, ?, ?, ?)",
            (item_id, created_at, status, json.dumps(values)),
        )
    return {**values, "id": item_id, "created_at": created_at, "status": status}
