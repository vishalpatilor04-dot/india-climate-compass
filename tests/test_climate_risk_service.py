import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.climate_risk_service import ClimateRiskService
from app.main import create_app
from app.imd_rainfall_archive import IMDRainfallArchive
from app.rainfall_intelligence import RainfallIntelligenceService


def decision(actual=800, complete=True, departure=-25.0, latest=None):
    rain = {
        "available": True,
        "anomaly": {
            "query": {"period": "jjas"},
            "actual": {"value": actual, "complete": complete, "valid_days": 122, "expected_days": 122},
            "normal": {"value": 1000, "method": "1991–2020 valid-year mean"},
            "departure": {"percentage": departure},
            "grid_cell": {"latitude": 21.125, "longitude": 79.125},
            "source": {"dataset": "IMD daily gridded rainfall", "source_url": "https://example.invalid/imd", "spatial_resolution_degrees": 0.25},
            "methodology": {"comparison": "matched JJAS totals"},
        },
        "trend": {"trend": {"slope_mm_per_year": 1.2, "valid_year_count": 30}},
    }
    return {
        "location": {"district": "Nagpur", "state": "Maharashtra", "selection_basis": "reference point", "latitude": 21.1458, "longitude": 79.0882},
        "selection": {"crop": "soybean", "growth_stage": "vegetative", "historical_rainfall_year": 2024},
        "climate": {"rainfall": rain, "enso": {"available": bool(latest), "latest": latest, "reason": "CPC unavailable"}, "soil_moisture": {"available": False, "status": "unavailable"}},
        "recommendations": [{"action": "Conditional action", "source": "ICAR contingency plan", "section": "Section 2", "url": "https://example.invalid/plan"}],
        "recommendation_status": "conditional_source_guidance", "message": "Conditional only.", "limitations": ["Grid-cell context only."],
    }


class DecisionStub:
    def __init__(self, payload): self.payload = payload
    def decide(self, district, crop, stage, year): return self.payload


class OisstStub:
    def list_cached_dates(self): return ["2024-06-01"]
    def lookup_region_mean(self, date):
        return {"observation": {"date": date, "complete": True, "value_c": 0.8, "valid_cell_count": 300, "expected_cell_count": 300, "valid_cell_fraction": 1.0}, "method": "cosine weighted mean", "region": "Niño 3.4", "interpretation": "Daily OISST diagnostic, not RONI/ONI."}


class ClimateRiskServiceTests(unittest.TestCase):
    def test_descriptive_trend_cache_reuses_immutable_verified_result(self):
        class Archive:
            available_verified_years = (2022, 2023, 2024)
            def __init__(self):
                self.entries = {year: {"status": "verified"} for year in self.available_verified_years}
        rainfall = RainfallIntelligenceService(Archive())
        calls = []
        rainfall._cell = lambda lat, lon, year: (0, 0, {"latitude": lat, "longitude": lon})
        def period(row, col, year, period, month):
            calls.append(year)
            return {"value": float(year - 2020) * 100, "complete": True}
        rainfall._period_value = period
        rainfall._source = lambda years: {"available_years": years}
        first = rainfall.trend(20.5, 78.5, period="jjas", start_year=2022, end_year=2024, rolling_window=2)
        first["trend"]["slope_mm_per_year"] = -500
        second = rainfall.trend(20.5, 78.5, period="jjas", start_year=2022, end_year=2024, rolling_window=2)
        self.assertEqual(len(calls), 3)
        self.assertAlmostEqual(second["trend"]["slope_mm_per_year"], 100)

    def test_separate_historical_indicators_and_hypothetical_calculation(self):
        svc = ClimateRiskService(DecisionStub(decision()), OisstStub())
        result = svc.scenario("nagpur", "soybean", "vegetative", 2024, 90)
        self.assertIsNone(result["assessment"]["risk_score"])
        self.assertEqual(result["risk_items"][0]["category"], "historical_rainfall_deficit_concern")
        self.assertEqual(result["indicators"]["rainfall"]["grid_cell"]["latitude"], 21.125)
        self.assertEqual(result["scenario"]["baseline_mm"], 800)
        self.assertEqual(result["scenario"]["scenario_mm"], 720)
        self.assertEqual(result["scenario"]["absolute_change_mm"], -80)
        self.assertEqual(result["indicators"]["sst_diagnostic"]["value"], 0.8)
        self.assertFalse(result["indicators"]["sst_diagnostic"]["is_official_enso_index"])
        self.assertFalse(result["official_alert"])
        self.assertFalse(result["indicators"]["soil_moisture"]["available"])

    def test_incomplete_season_never_becomes_zero_or_scenario(self):
        result = ClimateRiskService(DecisionStub(decision(actual=None, complete=False, departure=None))).scenario("nagpur", "soybean", "vegetative", 2024, 90)
        self.assertFalse(result["scenario"]["available"])
        self.assertIsNone(result["scenario"]["baseline_mm"])
        self.assertEqual(result["risk_items"][0]["category"], "insufficient_information")

    def test_zero_baseline_has_no_percentage_change(self):
        result = ClimateRiskService(DecisionStub(decision(actual=0, complete=True, departure=None))).scenario("nagpur", "soybean", "vegetative", 2024, 90)["scenario"]
        self.assertTrue(result["available"])
        self.assertEqual(result["scenario_mm"], 0)
        self.assertIsNone(result["percentage_change"])

    def test_sst_cache_absence_is_explicit(self):
        result = ClimateRiskService(DecisionStub(decision()), None).assess("nagpur", "soybean", "vegetative", 2024)
        sst = result["indicators"]["sst_diagnostic"]
        self.assertFalse(sst["available"])
        self.assertIsNone(sst["value"])
        self.assertEqual(sst["status"], "unavailable_no_cached_snapshot")

    def test_api_scenario_and_context_routes_validate_inputs(self):
        class Rainfall:
            def anomaly(self, lat, lon, year, period): return decision()["climate"]["rainfall"]["anomaly"]
            def trend(self, lat, lon, period, start_year, end_year, rolling_window): return decision()["climate"]["rainfall"]["trend"]
        class Enso:
            def get_indices(self): raise RuntimeError("offline")
        with tempfile.TemporaryDirectory() as td:
            client = TestClient(create_app(cache_dir=Path(td), rainfall_service=Rainfall(), enso_service=Enso()))
            params = {"district": "nagpur", "crop": "soybean", "stage": "vegetative", "year": 2024}
            context = client.get("/api/v1/climate-risk/context", params=params)
            self.assertEqual(context.status_code, 200)
            self.assertIsNone(context.json()["assessment"]["risk_score"])
            scenario = client.get("/api/v1/climate-risk/scenario", params={**params, "percent_of_baseline": 80})
            self.assertEqual(scenario.status_code, 200)
            self.assertTrue(scenario.json()["scenario"]["available"])
            self.assertEqual(scenario.json()["scenario"]["scenario_mm"], 640)
            self.assertEqual(client.get("/api/v1/climate-risk/scenario", params={**params, "district": "pune"}).status_code, 422)
            self.assertEqual(client.get("/api/v1/climate-risk/scenario", params={**params, "percent_of_baseline": 201}).status_code, 422)

    def test_real_archive_demonstration_journeys_nagpur_and_amravati(self):
        archive_path = Path(__file__).resolve().parents[1] / "data" / "rainfall" / "imd_025"
        archive = IMDRainfallArchive(archive_path)
        if 2024 not in archive.available_verified_years:
            self.skipTest("Verified 2024 IMD rainfall file is not present in this checkout")
        class OfflineEnso:
            def get_indices(self): raise RuntimeError("upstream intentionally offline in this local test")
        class EmptyOisst:
            def list_cached_dates(self): return []
        with tempfile.TemporaryDirectory() as td:
            client = TestClient(create_app(cache_dir=Path(td), enso_service=OfflineEnso(), service=EmptyOisst()))
            for district, expected_name in (("nagpur", "Nagpur"), ("amravati", "Amravati")):
                response = client.get("/api/v1/climate-risk/scenario", params={
                    "district": district, "crop": "soybean", "stage": "vegetative", "year": 2024, "percent_of_baseline": 90,
                })
                self.assertEqual(response.status_code, 200)
                payload = response.json()
                self.assertEqual(payload["location"]["district"], expected_name)
                self.assertTrue(payload["scenario"]["available"])
                self.assertEqual(payload["scenario"]["historical_year"], 2024)
                self.assertEqual(payload["scenario"]["period"], "JJAS")
                self.assertTrue(payload["indicators"]["rainfall"]["actual"]["complete"])
                self.assertIsNotNone(payload["indicators"]["rainfall"]["grid_cell"]["latitude"])
                self.assertFalse(payload["official_alert"])
                print(f"P6 real archive {expected_name} JJAS 2024: baseline={payload['scenario']['baseline_mm']} mm, scenario@90%={payload['scenario']['scenario_mm']} mm, grid={payload['indicators']['rainfall']['grid_cell']['latitude']},{payload['indicators']['rainfall']['grid_cell']['longitude']}")


if __name__ == "__main__":
    unittest.main()
