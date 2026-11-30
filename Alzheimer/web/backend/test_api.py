import os
import tempfile
import unittest
import warnings
from pathlib import Path

from fastapi.testclient import TestClient

from backend import api

MODEL_SYSTEM_DIR = Path(os.environ.get("MCI_RISK_SYSTEM_DIR", api.DEFAULT_SYSTEM_DIR))
MODEL_ASSETS_AVAILABLE = (
    (MODEL_SYSTEM_DIR / "mci_risk").is_dir()
    and (MODEL_SYSTEM_DIR / "runs" / "secondary_models.json").is_file()
)


class ApiRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.previous_database = os.environ.get("MCI_API_DB")
        os.environ["MCI_API_DB"] = str(Path(self.temp_dir.name) / "test.sqlite3")
        api._model_runtime.cache_clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            self.client = TestClient(api.app)

    def tearDown(self) -> None:
        self.client.close()
        api._model_runtime.cache_clear()
        if self.previous_database is None:
            os.environ.pop("MCI_API_DB", None)
        else:
            os.environ["MCI_API_DB"] = self.previous_database
        self.temp_dir.cleanup()

    def test_health_aliases_cors_and_route_schema(self) -> None:
        for path in ("/health", "/api/health"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)

        schema_paths = self.client.get("/openapi.json").json()["paths"]
        expected_paths = (
            "/api/cohort",
            "/cohort",
            "/api/patients",
            "/patients",
            "/api/patients/{patient_id}",
            "/patients/{patient_id}",
            "/api/feedback",
            "/feedback",
            "/api/patients/import-adni",
            "/patients/import-adni",
            "/api/predict",
            "/predict",
        )
        for path in expected_paths:
            self.assertIn(path, schema_paths)

        for origin in ("http://localhost:3000", "http://localhost:3001"):
            with self.subTest(origin=origin):
                options = self.client.options(
                    "/api/cohort",
                    headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
                )
                self.assertEqual(options.status_code, 200)
                self.assertEqual(options.headers["access-control-allow-origin"], origin)

    @unittest.skipUnless(MODEL_ASSETS_AVAILABLE, "The model artifacts are not available in this checkout.")
    def test_patient_prediction_crud_and_feedback(self) -> None:
        for path in ("/cohort", "/api/cohort"):
            cohort = self.client.get(path)
            self.assertEqual(cohort.status_code, 200, cohort.text)
            self.assertTrue(
                {
                    "total_patients",
                    "conversion_rate",
                    "mean_age",
                    "sex_breakdown",
                    "outcome_breakdown",
                    "age_distribution",
                    "mmse_distribution",
                }.issubset(cohort.json())
            )

        for path in ("/performance", "/api/performance"):
            self.assertEqual(self.client.get(path).status_code, 200)

        payload = {
            "name": "API test patient",
            "visit": "2025-11-27",
            "mci_years": 1,
            "sex": "Female",
            "age": 72,
            "education": 16,
            "mmse": 27,
            "faq": 3,
            "adas13": 17,
            "ravlt": 4,
            "mri_date": "2025-11-20",
            "hv": 6.4,
            "icv": 1500000,
            "entor": 3.5,
            "field": "3T",
            "cog_history": [
                {"date": "2024-01-01", "adas13": 15, "faq": 2},
                {"date": "2025-01-01", "adas13": 16, "faq": 3},
            ],
            "mri_history": [
                {
                    "date": "2024-01-15",
                    "hv": 6.8,
                    "icv": 1500000,
                    "entor": 3.7,
                    "field": "3T",
                }
            ],
            "starred": True,
        }
        patient = self.client.post("/api/patients", json=payload)
        self.assertEqual(patient.status_code, 200, patient.text)
        patient_id = patient.json()["id"]
        self.assertTrue(patient.json()["starred"])

        prediction = self.client.post("/api/predict", json={**payload, "patient_id": patient_id})
        self.assertEqual(prediction.status_code, 200, prediction.text)
        self.assertEqual(set(prediction.json()["risks"]), {"1_year", "2_year", "3_year"})
        self.assertIn("adas13_slope", prediction.json()["extracted_features"])
        self.assertIn("hippo_slope", prediction.json()["extracted_features"])

        self.assertEqual(self.client.get("/patients", params={"q": "api test"}).json()[0]["id"], patient_id)
        starred = self.client.patch(f"/api/patients/{patient_id}", json={"starred": True})
        self.assertTrue(starred.json()["starred"])
        self.assertTrue(self.client.delete(f"/patients/{patient_id}").json()["deleted"])

        created_feedback = self.client.post(
            "/api/feedback", json={"agreement": "Agree", "comment": "API test feedback"}
        )
        self.assertEqual(created_feedback.status_code, 200, created_feedback.text)
        self.assertEqual(len(self.client.get("/feedback").json()), 1)


if __name__ == "__main__":
    unittest.main()
