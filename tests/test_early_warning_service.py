import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.early_warning_service import build_early_warning, forecast_availability
from app.main import create_app


class WarningServiceTests(unittest.TestCase):
    def decision(self, rainfall=True, enso=True):
        return {
            "location": {"district": "Nagpur", "selection_basis": "reference point", "latitude": 21.14, "longitude": 79.08},
            "selection": {"crop": "soybean", "crop_name": "Soybean", "growth_stage": "vegetative", "growth_stage_name": "Vegetative", "historical_rainfall_year": 2024},
            "climate": {
                "rainfall": {"available": rainfall, "anomaly": {"actual": {"value": 800, "complete": True}}},
                "enso": {"available": enso, "latest": None},
                "soil_moisture": {"available": False, "status": "unavailable"},
            },
            "recommendations": [{"source": "CRIDA plan", "section": "Section 2"}],
            "limitations": ["Historical grid cell only."],
        }

    def test_source_registry_is_explicit_and_has_no_forecast_values(self):
        status = forecast_availability()
        self.assertFalse(status["available"])
        self.assertIsNone(status["forecast"])
        self.assertIsNone(status["issue_time"])
        self.assertEqual({s["name"] for s in status["sources"]}, {"India Meteorological Department public API", "ECMWF Open Data", "NOAA NCEP GFS"})
        self.assertTrue(all(s["application_status"] == "not_connected" for s in status["sources"]))

    def test_missing_current_forecast_never_emits_operational_alert(self):
        result = build_early_warning("nagpur", "soybean", "vegetative", self.decision())
        self.assertEqual(result["status"], "insufficient_data")
        self.assertFalse(result["official_alert"])
        self.assertEqual(len(result["alerts"]), 1)
        self.assertEqual(result["alerts"][0]["category"], "insufficient_data")
        self.assertIsNone(result["alerts"][0]["data_timestamp"])
        self.assertIn("No live forecast", " ".join(result["alerts"][0]["limitations"]))
        self.assertEqual(len(result["evidence"]["conditional_agricultural_guidance"]), 1)

    def test_missing_historical_and_enso_evidence_is_reported(self):
        result = build_early_warning("nagpur", "wheat", "flowering", self.decision(False, False))
        self.assertIn("verified historical rainfall context", result["missing_evidence"])
        self.assertIn("latest NOAA CPC ENSO context", result["missing_evidence"])
        self.assertIn("verified soil-moisture measurements", result["missing_evidence"])

    def test_routes_return_real_status_and_validate_context_inputs(self):
        class Rain:
            def anomaly(self, lat, lon, year, period):
                return {"actual": {"value": 700, "complete": True, "valid_days": 122, "expected_days": 122}, "normal": {"value": 800}, "departure": {"percentage": -12.5}, "grid_cell": {"latitude": lat, "longitude": lon}}
            def trend(self, lat, lon, period, start_year, end_year, rolling_window):
                return {"trend": {"valid_year_count": 30}}
        class Enso:
            def get_indices(self):
                raise RuntimeError("upstream unavailable")

        with tempfile.TemporaryDirectory() as temporary:
            app = create_app(cache_dir=Path(temporary), rainfall_service=Rain(), enso_service=Enso())
            client = TestClient(app)
            status = client.get("/api/v1/forecasts/status")
            self.assertEqual(status.status_code, 200)
            self.assertFalse(status.json()["available"])
            result = client.get("/api/v1/early-warning", params={"district": "nagpur", "crop": "soybean", "stage": "vegetative", "year": 2024})
            self.assertEqual(result.status_code, 200)
            payload = result.json()
            self.assertEqual(payload["status"], "insufficient_data")
            self.assertEqual(payload["evidence"]["historical_rainfall"]["anomaly"]["actual"]["value"], 700)
            self.assertEqual(payload["evidence"]["soil_moisture"]["status"], "unavailable_no_verified_source_data")
            self.assertEqual(client.get("/api/v1/early-warning", params={"district": "pune", "crop": "soybean", "stage": "vegetative"}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
