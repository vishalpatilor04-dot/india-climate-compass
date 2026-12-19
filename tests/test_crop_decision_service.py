import unittest

from app.crop_decision_service import CROPS, DISTRICTS, KNOWLEDGE_BASE, STAGES, CropDecisionService
from fastapi.testclient import TestClient
from app.main import create_app
from pathlib import Path
import tempfile


class StubRainfall:
    def __init__(self, fail=False):
        self.fail = fail

    def anomaly(self, lat, lon, year, period):
        if self.fail:
            raise RuntimeError("archive unavailable")
        return {"actual": {"value": 650.0, "complete": True}, "normal": {"value": 800.0}, "departure": {"percentage": -18.75}, "grid_cell": {"latitude": lat, "longitude": lon}}

    def trend(self, lat, lon, period, start_year, end_year, rolling_window):
        if self.fail:
            raise RuntimeError("archive unavailable")
        return {"trend": {"slope_mm_per_year": -1.4, "r_squared": 0.1, "valid_year_count": 30}}


class StubEnso:
    def get_indices(self):
        return {"latest": {"roni": {"year": 2024, "season": "JAS", "anomaly_c": 0.7, "phase": "El Niño"}}, "sources": {"roni": {"name": "NOAA CPC RONI"}}}


class CropDecisionServiceTests(unittest.TestCase):
    def test_catalog_inputs_and_recommendation_sources_are_valid(self):
        self.assertEqual(set(CROPS), {"soybean", "cotton", "chickpea", "pigeonpea", "wheat"})
        self.assertEqual(set(DISTRICTS), {"nagpur", "amravati", "akola", "wardha", "yavatmal"})
        self.assertEqual(set(STAGES), {"establishment", "vegetative", "flowering", "maturity"})
        for row in KNOWLEDGE_BASE:
            self.assertTrue(row["source"] and row["section"] and row["url"] and row["limitations"])

    def test_supported_amravati_rule_and_separate_historical_context(self):
        result = CropDecisionService(StubRainfall(), StubEnso()).decide("amravati", "soybean", "establishment", 2024)
        self.assertEqual(result["recommendation_status"], "conditional_source_guidance")
        self.assertTrue(result["recommendations"])
        self.assertEqual(result["confidence"]["type"], "source_match_only")
        self.assertTrue(result["climate"]["rainfall"]["available"])
        self.assertEqual(result["climate"]["enso"]["index"], "RONI")
        self.assertFalse(result["risk"]["operational_warning"])
        self.assertFalse(result["risk"]["official_alert"])
        self.assertEqual(result["risk"]["category"], "historical_within_reference_band")
        self.assertFalse(result["climate"]["soil_moisture"]["available"])

    def test_unsupported_documented_combination_returns_no_action(self):
        result = CropDecisionService(StubRainfall(), StubEnso()).decide("nagpur", "wheat", "flowering", 2024)
        self.assertEqual(result["recommendation_status"], "no_applicable_source_rule")
        self.assertEqual(result["recommendations"], [])

    def test_missing_rainfall_and_enso_are_explicit(self):
        result = CropDecisionService(StubRainfall(fail=True), None).decide("nagpur", "chickpea", "vegetative", 2024)
        self.assertEqual(result["risk"]["category"], "insufficient_information")
        self.assertFalse(result["climate"]["rainfall"]["available"])
        self.assertFalse(result["climate"]["enso"]["available"])

    def test_incomplete_jjas_is_not_classified_from_partial_total(self):
        rainfall = StubRainfall()
        rainfall.anomaly = lambda lat, lon, year, period: {"actual": {"value": 100.0, "complete": False}, "normal": {"value": 800.0}, "departure": {"percentage": -87.5}}
        result = CropDecisionService(rainfall, None).decide("nagpur", "cotton", "vegetative", 2024)
        self.assertEqual(result["risk"]["category"], "climate_uncertainty")
        self.assertIn("incomplete", result["risk"]["basis"])

    def test_rainfall_result_does_not_claim_current_farm_dry_spell(self):
        result = CropDecisionService(StubRainfall(), StubEnso()).decide("amravati", "soybean", "vegetative", 2024)
        text = result["message"] + " " + " ".join(result["limitations"])
        self.assertIn("not a weather forecast", text)
        self.assertIn("not establish", result["message"])

    def test_route_validates_supported_inputs_and_returns_real_schema(self):
        with tempfile.TemporaryDirectory() as temporary:
            app = create_app(cache_dir=Path(temporary), rainfall_service=StubRainfall(), enso_service=StubEnso())
            client = TestClient(app)
            response = client.get("/api/v1/crops/decision", params={"district": "amravati", "crop": "soybean", "stage": "establishment", "year": 2024})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["location"]["selection_basis"], "district reference point; not an area or district average")
            self.assertTrue(response.json()["recommendations"][0]["url"].startswith("https://"))
            self.assertEqual(client.get("/api/v1/crops/decision", params={"district": "unknown", "crop": "soybean", "stage": "establishment"}).status_code, 422)
            self.assertEqual(client.get("/api/v1/crops/decision", params={"district": "nagpur", "crop": "unknown", "stage": "establishment"}).status_code, 422)
            self.assertEqual(client.get("/api/v1/crops/decision", params={"district": "nagpur", "crop": "soybean", "stage": "unknown"}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
