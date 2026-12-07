"""API tests. Run from the web folder:  python -m pytest backend

Tests that need the model results (system/runs) or the ADNI data (system/data) are skipped when they are absent.
"""
from __future__ import annotations

import io
import re
import zipfile
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import api, runtime

SYSTEM = runtime.system_dir()
HAS_MODELS = (SYSTEM / "runs" / "secondary_models.json").is_file()
HAS_COHORT = (SYSTEM / "runs" / "train_inputs.csv").is_file()
TEST_DATA = SYSTEM / "data" / "test"
needs_models = pytest.mark.skipif(not HAS_MODELS, reason="model results (system/runs) are not available")
needs_cohort = pytest.mark.skipif(not HAS_COHORT, reason="run `python train.py --inputs-only` in the system folder")
TODAY = date.today().strftime("%d/%m/%Y")

PATIENT = {
    "visit": "2025-11-27", "mci_years": 1, "sex": "Female", "age": 72, "education": 16, "mmse": 27, "faq": 3,
    "adas13": 17, "ravlt": 4, "mri_date": "2025-11-20", "hv": 6400, "icv": 1500000, "entor": 3.5, "field": "3T",
    "cog_history": [{"date": "2024-01-01", "adas13": 15, "faq": 2}, {"date": "2025-01-01", "adas13": 16, "faq": 3}],
    "mri_history": [{"date": "2024-01-15", "hippo": 6800, "icv": 1500000, "entor": 3.7, "field": "3T"}],
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MCI_API_DB", str(tmp_path / "test.sqlite"))
    with TestClient(api.app) as c:
        yield c


def test_health_aliases_and_cors(client):
    for path in ("/health", "/api/health"):
        assert client.get(path).json()["status"] == "ok"
    paths = client.get("/openapi.json").json()["paths"]
    for path in ("/api/patients", "/api/patients/{patient_id}", "/api/patients/import-adni", "/api/predict",
                 "/api/performance", "/api/cohort", "/api/training-cohort", "/api/training-cohort/{rid}",
                 "/api/feedback", "/api/meta"):
        assert path in paths
    pre = client.options("/api/cohort", headers={"Origin": "http://localhost:3000",
                                                 "Access-Control-Request-Method": "GET"})
    assert pre.headers["access-control-allow-origin"] == "http://localhost:3000"


@needs_models
def test_unnamed_patients_get_serial_and_date(client):
    first = client.post("/api/patients", json=PATIENT)
    assert first.status_code == 200, first.text
    assert first.json()["patient"]["name"] == f"1-{TODAY}"
    second = client.post("/api/patients", json={**PATIENT, "name": "   "}).json()
    assert second["patient"]["name"] == f"2-{TODAY}"
    named = client.post("/api/patients", json={**PATIENT, "name": "Nguyen Van A"}).json()
    assert named["patient"]["name"] == "Nguyen Van A"
    assert client.get("/api/meta").json()["default_name_example"] == f"1-{TODAY}"


@needs_models
def test_patient_assessment_crud(client):
    created = client.post("/api/patients", json={**PATIENT, "name": "API test"}).json()
    pid, a = created["patient"]["id"], created["assessment"]
    assert a["model"]["code"] == "M2" and a["most_complete_model"] == "M3"
    assert [h["days"] for h in a["horizons"]] == [365, 730, 1095]
    two = next(h for h in a["horizons"] if h["days"] == 730)
    assert 0 < two["low"] <= two["risk"] <= two["high"] < 1 and 0 <= two["cohort"]["share_below"] <= 1
    assert a["drivers"] and a["summary"].startswith("**API test") and a["comparison"]["models"]

    detail = client.get(f"/api/patients/{pid}", params={"model": "M0"}).json()["assessment"]
    assert detail["model"]["code"] == "M0" and detail["best_model"] == "M2"
    listed = client.get("/api/patients", params={"q": "api"}).json()
    assert [p["id"] for p in listed] == [pid] and listed[0]["risk"]["model"] == "M2"
    assert client.patch(f"/api/patients/{pid}", json={"starred": True}).json()["starred"] is True
    assert client.delete(f"/api/patients/{pid}").json()["deleted"]
    assert client.get(f"/api/patients/{pid}").status_code == 404


@needs_models
def test_invalid_entries_are_rejected(client):
    late_mri = client.post("/api/predict", json={**PATIENT, "mri_date": "2025-12-30"})
    assert late_mri.status_code == 422 and "after the visit" in late_mri.json()["detail"]
    amyloid = client.post("/api/predict", json={**PATIENT, "on_anti_amyloid": True})
    assert amyloid.status_code == 422 and "anti-amyloid" in amyloid.json()["detail"]
    clinical_only = client.post("/api/predict", json={k: v for k, v in PATIENT.items()
                                                      if k not in {"hv", "icv", "entor", "mri_date", "mri_history"}})
    assert clinical_only.json()["model"]["code"] == "M0"        # models are nested: no MRI -> clinical only
    assert "M1" in clinical_only.json()["unavailable"]


@needs_models
def test_performance_has_ten_calibration_groups(client):
    perf = client.get("/api/performance").json()
    cal = perf["calibration"]["730"]
    assert set(cal) == {"M0", "M1", "M2", "M3"}
    for groups in cal.values():
        assert len(groups) == 10
        assert all(0 <= g["predicted"] <= 1 and 0 <= g["observed"] <= 1 for g in groups)
    assert perf["summary"]["auc_cv"] > 0.5 and perf["decision_curve"]["730"]
    assert {c["model"] for c in perf["confusion"]["cv"]} == {"M0", "M1", "M2", "M3"}


@needs_cohort
def test_training_cohort_list_and_participant(client):
    page = client.get("/api/training-cohort", params={"page_size": 5}).json()
    assert page["participants"] > 1000 and len(page["items"]) == 5
    rid = page["items"][0]["RID"]
    detail = client.get(f"/api/training-cohort/{rid}").json()
    assert detail["visit"] == detail["visits"][-1]["visit"]
    assert detail["assessment"] is None or detail["assessment"]["name"] == f"RID {rid}"
    assert client.get("/api/training-cohort/999999").status_code == 404
    cohort = client.get("/api/cohort").json()
    assert cohort["available"] and cohort["participants"] == page["participants"]


def _export(folder: Path, rids: list[int], names: dict[int, str]) -> io.BytesIO:
    """Small ADNI export of the given participants; PTDEMOG gets a PTNAME column for `names`."""
    import pandas as pd

    runtime.ensure_package()
    from mci_risk.config import OPTIONAL_TABLES, REQUIRED_TABLES
    from mci_risk.data import read_table

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for table in REQUIRED_TABLES + OPTIONAL_TABLES[:1]:
            d = read_table(folder, table)
            d = d[d.RID.isin(rids)]
            if table == "PTDEMOG":
                d = d.assign(PTNAME=d.RID.map(names).fillna(""))
            z.writestr(f"export/{table}.csv", pd.DataFrame(d).to_csv(index=False))
    buf.seek(0)
    return buf


@needs_models
@pytest.mark.skipif(not (TEST_DATA / "Clinical_Data" / "DXSUM.csv").is_file(), reason="needs system/data/test")
def test_import_uses_names_from_data_or_default_names(client):
    runtime.ensure_package()
    from mci_risk.data import Sources, eligible_points

    rids = sorted(eligible_points(Sources(TEST_DATA).vis).RID.unique())[:6]
    zip_file = _export(TEST_DATA, rids, {int(rids[0]): "Tran Thi B"})
    result = client.post("/api/patients/import-adni", files={"file": ("export.zip", zip_file, "application/zip")})
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["added"] > 0 and body["skipped_train"] == 0 and body["named"] == 1
    names = {p["rid"]: p["name"] for p in client.get("/api/patients").json()}
    assert names[int(rids[0])] == "Tran Thi B"
    defaults = sorted(int(n.split("-")[0]) for r, n in names.items() if r != int(rids[0]))
    assert defaults == list(range(1, len(defaults) + 1))
    assert all(re.fullmatch(rf"\d+-{re.escape(TODAY)}", n) for r, n in names.items() if r != int(rids[0]))


@needs_models
def test_bad_zip_is_rejected(client):
    bad = client.post("/api/patients/import-adni",
                      files={"file": ("x.zip", io.BytesIO(b"not a zip"), "application/zip")})
    assert bad.status_code == 422


def test_feedback_roundtrip(client):
    created = client.post("/api/feedback", json={"agreement": "Disagree", "comment": "Recent delirium",
                                                 "tags": ["Cognitive fluctuation"]})
    assert created.json()["status"] == "Flagged for follow-up"
    assert len(client.get("/api/feedback").json()) == 1
    assert client.post("/api/feedback", json={"agreement": "Disagree", "comment": " "}).status_code == 422


def test_unexpected_errors_keep_cors_headers(tmp_path, monkeypatch):
    monkeypatch.setenv("MCI_API_DB", str(tmp_path / "t.sqlite"))
    monkeypatch.setattr(api, "patient_store", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with TestClient(api.app, raise_server_exceptions=False) as c:
        r = c.get("/api/patients", headers={"Origin": "http://localhost:3000"})
    assert r.status_code == 500 and "boom" in r.json()["detail"]
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"


@needs_models
def test_my_patients_cohort_excludes_training_participants(client):
    assert client.get("/api/cohort/patients").json()["available"] is False
    for name in ("", "Named"):
        assert client.post("/api/patients", json={**PATIENT, "name": name}).status_code == 200
    runtime.ensure_package()
    from mci_risk.partition import load_partition
    from mci_risk.store import ProfileRow

    train_rid = next(r for r, side in load_partition().items() if side == "train")
    api.patient_store().upsert([ProfileRow(f"ZIP:{train_rid}:2020-01-01", "", "2020-01-01", '{"age": 70}')])
    cohort = client.get("/api/cohort/patients").json()
    assert cohort["patients"] == 2 and cohort["excluded_training"] == 1
    assert cohort["source"] == [{"label": "Manual entry", "count": 2}]
    assert cohort["with_estimate"] == 2 and sum(b["count"] for b in cohort["risk"]) == 2
    assert cohort["median_age"] == 72 and cohort["models"] == [{"label": "M2", "count": 2}]
