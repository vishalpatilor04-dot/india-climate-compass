import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from datetime import date

from app.enso_service import NOAAEnsoService, classify_periods, parse_cpc_index
from app.oisst_service import OISSTService
from app.main import create_app
from app.rainfall_intelligence import RainfallIntelligenceService
from fastapi.testclient import TestClient


def fixture_index(name="RONI", values=None):
    rows = []
    seasons = ("DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ")
    for year in range(1950, 1993):
        for season in seasons:
            v = values if values is not None else 0.1
            rows.append(f"{season} {year} {v:+.2f}" if name == "RONI" else f"{season} {year} 25.00 {v:+.2f}")
    return ("SEAS YR ANOM\n" if name == "RONI" else "SEAS YR TOTAL ANOM\n") + "\n".join(rows)


class CpcParserTests(unittest.TestCase):
    def test_parse_roni_and_oni_formats_and_year_coverage(self):
        roni = parse_cpc_index(fixture_index("RONI"), "RONI")
        oni = parse_cpc_index(fixture_index("ONI"), "ONI")
        self.assertEqual(len(roni), 516)
        self.assertEqual(len(oni), 516)
        self.assertEqual(oni[0]["mean_sst_c"], 25.0)

    def test_reject_empty_bad_header_and_duplicate_period(self):
        for raw in ("", "wrong header\n"):
            with self.assertRaises(ValueError):
                parse_cpc_index(raw, "RONI")
        body = fixture_index().replace("DJF 1950 +0.10", "DJF 1950 +0.10\nDJF 1950 +0.10")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_cpc_index(body, "RONI")

    def test_event_requires_five_consecutive_seasons_and_gaps_break_events(self):
        rows = [{"year": 2000, "season": s, "anomaly_c": 0.7} for s in ("DJF", "JFM", "FMA", "MAM", "AMJ")]
        classified, events = classify_periods(rows)
        self.assertEqual(len(events), 1)
        self.assertTrue(all(row["phase"] == "el_nino" for row in classified))
        rows.pop(2)
        _, events = classify_periods(rows)
        self.assertEqual(events, [])


class EnsoCacheTests(unittest.TestCase):
    def test_valid_upstream_data_is_cached_with_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            svc = NOAAEnsoService(Path(td))
            response = Mock(content=fixture_index().encode(), headers={"Last-Modified": "Thu, 01 Jan 2026 00:00:00 GMT"})
            response.raise_for_status.return_value = None
            with patch("app.enso_service.requests.get", return_value=response):
                rows, meta = svc._load_source("roni")
            self.assertEqual(len(rows), 516)
            self.assertEqual(meta["cache_status"], "live")
            with patch("app.enso_service.requests.get", side_effect=AssertionError("fresh cache should be reused")):
                _, fresh = svc._load_source("roni")
            self.assertEqual(fresh["cache_status"], "fresh_cache")

    def test_network_failure_uses_valid_stale_cache(self):
        with tempfile.TemporaryDirectory() as td:
            svc = NOAAEnsoService(Path(td))
            svc._atomic_write(svc.cache_dir / "roni.ascii.txt", fixture_index().encode())
            with patch("app.enso_service.requests.get", side_effect=OSError("offline")):
                _, meta = svc._load_source("roni")
            self.assertEqual(meta["cache_status"], "stale_cache")


class OisstRegionTests(unittest.TestCase):
    def test_region_bounds_weighting_and_missing_cell_threshold(self):
        with tempfile.TemporaryDirectory() as td:
            svc = OISSTService(Path(td))
            # Compact array arranged at the standard region's edge/interior sample locations.
            arr = np.full((720, 1440), np.nan, dtype=np.float32)
            lats = np.linspace(89.875, -89.875, 720)
            lons = np.linspace(-179.875, 179.875, 1440)
            lat_idx = np.flatnonzero((lats >= -5) & (lats <= 5))
            lon_idx = np.flatnonzero((lons >= -170) & (lons <= -120))
            arr[np.ix_(lat_idx, lon_idx)] = 1.25
            with patch.object(svc, "ensure_netcdf", return_value=(Path(td) / "x", {"date": "2015-11-15", "status": "final"})), \
                    patch.object(svc, "_get_normalized_grid", return_value=(arr, lats, lons, {})):
                result = svc.lookup_region_mean("2015-11-15")
            self.assertAlmostEqual(result["observation"]["value_c"], 1.25, places=3)
            self.assertTrue(result["is_official_enso_index"] is False)
            arr[np.ix_(lat_idx, lon_idx)] = np.nan
            arr[lat_idx[0], lon_idx[0]] = 1.0
            with patch.object(svc, "ensure_netcdf", return_value=(Path(td) / "x", {"date": "2015-11-15", "status": "final"})), \
                    patch.object(svc, "_get_normalized_grid", return_value=(arr, lats, lons, {})):
                result = svc.lookup_region_mean("2015-11-15")
            self.assertIsNone(result["observation"]["value_c"])


class EnsoApiTests(unittest.TestCase):
    def test_indices_endpoint_returns_injected_official_feed_and_unavailable_is_explicit(self):
        class IndexService:
            def get_indices(self):
                return {"indices": {"roni": [], "oni": []}, "sources": {"roni": {"available": True}}, "latest": {"roni": None, "oni": None}}
        with tempfile.TemporaryDirectory() as td:
            client = TestClient(create_app(cache_dir=Path(td), enso_service=IndexService()))
            response = client.get("/api/climate/enso/indices")
            self.assertEqual(response.status_code, 200)
            self.assertIn("indices", response.json())
        class Oisst:
            def lookup_region_mean(self, day, comparison):
                return {"observation": {"date": day}, "comparison": {"date": comparison}, "is_official_enso_index": False}
        with tempfile.TemporaryDirectory() as td:
            client = TestClient(create_app(cache_dir=Path(td), service=Oisst()))
            response = client.get("/api/climate/enso/nino34?date=2015-11-15&comparison_date=2010-11-15")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["observation"]["date"], "2015-11-15")
            self.assertEqual(client.get("/api/climate/enso/nino34?date=bad").status_code, 422)
        class Offline:
            def get_indices(self):
                from app.enso_service import EnsoIndexError
                raise EnsoIndexError("offline")
        with tempfile.TemporaryDirectory() as td:
            response = TestClient(create_app(cache_dir=Path(td), enso_service=Offline())).get("/api/climate/enso/indices")
            self.assertEqual(response.status_code, 503)


class MonsoonLinkageTests(unittest.TestCase):
    def test_jjas_pairing_masks_missing_years_and_labels_calculated_normal(self):
        class Metadata:
            latitude = np.array([10., 20.])
            longitude = np.array([70., 80.])
        class Dataset:
            metadata = Metadata()
        class Archive:
            entries = {year: {"status": "verified"} for year in range(1991, 2021)} | {2021: {"status": "verified"}}
            @property
            def available_verified_years(self): return tuple(self.entries)
            def normal(self, *args, **kwargs):
                return {"values_mm": np.ma.array([[500., 500.], [500., 500.]]), "valid_year_count_by_cell": np.ones((2,2)), "valid_years": list(range(1991,2021)), "minimum_years_per_cell": 24, "year_fraction_threshold": .8}
            def open_year(self, year): return Dataset()
            def aggregate(self, start, end):
                return {"values": np.ma.array([[600., 600.], [600., 600.]]), "complete": True}
        svc = RainfallIntelligenceService(Archive())
        result = svc.enso_jjas_relationship([{"year": 2021, "season": "JAS", "anomaly_c": .8, "phase": "el_nino"}])
        record = next(row for row in result["years"] if row["year"] == 2021)
        self.assertTrue(record["available"])
        self.assertEqual(record["departure_mm"], 100.0)
        self.assertEqual(record["enso_phase"], "el_nino")
        self.assertIn("not an official", result["reference"]["normal_type"])


if __name__ == "__main__":
    unittest.main()
