from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.imd_rainfall_archive import ArchiveError, IMDRainfallArchive  # noqa: E402
from app.main import create_app  # noqa: E402
from app.rainfall_intelligence import (  # noqa: E402
    RainfallIntelligenceService, calculate_departure, rainfall_band,
)
sys.path.insert(0, str(BACKEND / "scripts"))
from acquire_imd_rainfall import can_resume  # noqa: E402


ARCHIVE = BACKEND / "data" / "rainfall" / "imd_025"


class TestSyntheticArchiveManifest(unittest.TestCase):
    """Synthetic manifest exercises gating only; it contains no rainfall values."""

    def test_unverified_year_cannot_be_opened(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "manifest.json").write_text(json.dumps({"years": [
                {"year": 2020, "status": "download_failed"},
                {"year": 2021, "status": "unavailable"},
            ]}), encoding="utf-8")
            archive = IMDRainfallArchive(root)
            self.assertEqual(archive.coverage.unavailable_years, (2021,))
            with self.assertRaises(ArchiveError):
                archive.open_year(2020)
            with self.assertRaises(ArchiveError):
                archive.open_year(2021)
            result = archive.aggregate(date(2020, 1, 1), date(2020, 1, 2), cell=(0, 0))
            self.assertFalse(result["complete"])
            self.assertEqual(result["missing_dates"], (date(2020, 1, 1), date(2020, 1, 2)))
            self.assertTrue(np.ma.is_masked(result["values"]))

    def test_interrupted_download_resume_requires_matching_range(self):
        # Transport-only logic; it creates no climate observations.
        self.assertTrue(can_resume(100, 206, "bytes 100-199/200"))
        self.assertFalse(can_resume(100, 200, None))  # server ignored Range; restart from byte zero
        self.assertFalse(can_resume(100, 206, "bytes 0-99/200"))  # wrong offset must never be appended
        self.assertFalse(can_resume(0, 206, "bytes 0-99/200"))

    def test_departure_zero_normal_and_internal_risk_boundaries(self):
        self.assertEqual(calculate_departure(12.0, 10.0), (2.0, 20.0, None))
        self.assertEqual(calculate_departure(12.0, 0.0), (12.0, None, "normal is zero"))
        self.assertEqual(calculate_departure(None, 10.0), (None, None, "actual or normal unavailable"))
        self.assertEqual(rainfall_band(-20.01), "below_reference")
        self.assertEqual(rainfall_band(-20), "within_reference_band")
        self.assertEqual(rainfall_band(20), "within_reference_band")
        self.assertEqual(rainfall_band(20.01), "above_reference")
        self.assertEqual(rainfall_band(None), "unavailable")


@unittest.skipUnless((ARCHIVE / "raw" / "imd_rainfall_2024.nc").is_file(), "real Phase 2B 2024 file not installed")
class TestRealVerifiedIMDArchive(unittest.TestCase):
    """Integration checks against actual official downloads in managed storage."""

    def setUp(self):
        self.archive = IMDRainfallArchive(ARCHIVE)

    def test_real_years_checksum_gated_and_2024_observation(self):
        self.assertIn(2024, self.archive.coverage.verified_years)
        result = self.archive.query_grid_cell(21.25, 79.0, "2024-06-15", lookup="exact")
        self.assertEqual(result.lookup_method, "exact")
        self.assertAlmostEqual(result.rainfall_mm, 0.1869479, places=5)
        self.assertEqual(result.units, "mm")

    def test_cross_year_query_and_real_jjas_total(self):
        result = self.archive.aggregate(date(2023, 12, 31), date(2024, 1, 1), cell=(59, 50))
        self.assertTrue(result["complete"])
        self.assertEqual(result["valid_days"], 2)
        self.assertAlmostEqual(float(result["values"]), 0.0)
        jjas = self.archive.aggregate(date(2024, 6, 1), date(2024, 9, 30), cell=(59, 50))
        self.assertTrue(jjas["complete"])
        self.assertAlmostEqual(float(jjas["values"]), 1136.1173, places=3)

    def test_grid_aggregate_reports_completeness_per_cell(self):
        result = self.archive.aggregate(date(2024, 6, 1), date(2024, 6, 2))
        self.assertEqual(result["complete"].shape, (129, 135))
        self.assertEqual(result["values"].shape, (129, 135))
        self.assertTrue(np.array_equal(np.ma.getmaskarray(result["values"]), ~result["complete"]))

    def test_1991_2020_normal_uses_actual_verified_years(self):
        normal = self.archive.normal(1991, 2020, period="annual")
        self.assertEqual(len(normal["valid_years"]), 30)
        self.assertEqual(normal["minimum_years_per_cell"], 24)
        self.assertEqual(int(normal["valid_year_count_by_cell"][59, 50]), 30)
        self.assertAlmostEqual(float(normal["values_mm"][59, 50]), 1092.7553, places=3)

    def test_short_period_is_never_labeled_a_normal(self):
        with self.assertRaises(ArchiveError):
            self.archive.normal(2024, 2024, period="annual")

    def test_real_anomaly_comparison_risk_and_trend(self):
        service = RainfallIntelligenceService(self.archive)
        anomaly = service.anomaly(21.25, 79.0, 2024, period="annual")
        self.assertAlmostEqual(anomaly["departure"]["absolute_mm"], 247.3191, places=3)
        self.assertAlmostEqual(anomaly["departure"]["percentage"], 22.6326, places=3)
        self.assertEqual(anomaly["query"]["reference_period"], [1991, 2020])
        comparison = service.compare(21.25, 79.0, 2024, 2023, period="jjas")
        self.assertTrue(comparison["completeness"]["actual_complete"])
        risk = service.risk(21.25, 79.0, 2024, period="jjas")
        self.assertEqual(risk["indicator"]["category"], "within_reference_band")
        self.assertEqual(risk["indicator"]["official_status"], "internal indicator; not an IMD drought/excess declaration")
        trend = service.trend(21.25, 79.0, period="annual", start_year=1991, end_year=2024)
        self.assertEqual(trend["trend"]["valid_year_count"], 34)
        self.assertAlmostEqual(trend["trend"]["slope_mm_per_year"], 4.45796, places=3)


@unittest.skipUnless((ARCHIVE / "raw" / "imd_rainfall_2024.nc").is_file(), "real Phase 2B 2024 file not installed")
class TestRainfallAPIIntegration(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app())

    def test_daily_and_historical_grid_cell_endpoints_use_real_data(self):
        daily = self.client.get("/api/climate/rainfall/daily?lat=21.25&lon=79&date=2024-06-15")
        self.assertEqual(daily.status_code, 200)
        self.assertAlmostEqual(daily.json()["actual"]["value"], 0.1869479, places=5)
        monthly = self.client.get("/api/climate/rainfall/period?lat=21.25&lon=79&year=2024&period=monthly&month=6")
        self.assertEqual(monthly.status_code, 200)
        body = monthly.json()
        self.assertEqual(body["source"]["spatial_resolution_degrees"], 0.25)
        self.assertEqual(body["actual"]["units"], "mm")
        self.assertAlmostEqual(body["actual"]["value"], 148.6291, places=3)

    def test_invalid_coordinates_and_period_parameters_are_rejected(self):
        bad_coordinate = self.client.get("/api/climate/rainfall/daily?lat=95&lon=79&date=2024-06-15")
        self.assertEqual(bad_coordinate.status_code, 422)
        bad_period = self.client.get("/api/climate/rainfall/period?lat=21.25&lon=79&year=2024&period=annual&month=6")
        self.assertEqual(bad_period.status_code, 422)


if __name__ == "__main__":
    unittest.main()
