"""Unit and API tests for Copernicus ERA5 wind processing service."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xarray as xr
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.era5_wind_service import (  # noqa: E402
    ERA5WindService,
    compute_wind_speed_and_direction,
    degrees_to_compass,
)
from app.main import create_app  # noqa: E402


class TestERA5WindService(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.tmpdir.name) / "cache"
        self.wind_svc = ERA5WindService(self.cache_dir, browser_stride=1)
        self.client = TestClient(create_app(cache_dir=self.cache_dir, wind_service=self.wind_svc))

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_meteorological_wind_speed_and_direction_vectors(self) -> None:
        """Verify meteorological FROM-direction convention against known orthogonal and calm vectors."""
        # West (+u), East (-u), South (+v), North (-v), Southwest (+u,+v), Calm (0,0)
        u = np.array([10.0, -10.0, 0.0, 0.0, 5.0, 0.0], dtype=np.float32)
        v = np.array([0.0, 0.0, 10.0, -10.0, 5.0, 0.0], dtype=np.float32)
        speed, direction = compute_wind_speed_and_direction(u, v)

        expected_speed = [10.0, 10.0, 10.0, 10.0, math.hypot(5.0, 5.0), 0.0]
        for got, exp in zip(speed, expected_speed):
            self.assertAlmostEqual(float(got), exp, places=4)

        self.assertAlmostEqual(float(direction[0]), 270.0, places=3)  # From West, blowing East
        self.assertAlmostEqual(float(direction[1]), 90.0, places=3)   # From East (Trade wind), blowing West
        self.assertAlmostEqual(float(direction[2]), 180.0, places=3)  # From South, blowing North
        self.assertAlmostEqual(float(direction[3]), 0.0, places=3)    # From North, blowing South
        self.assertAlmostEqual(float(direction[4]), 225.0, places=3)  # SW Monsoon blowing NE
        self.assertTrue(np.isnan(direction[5]))                       # Calm -> undefined bearing

        self.assertEqual(degrees_to_compass(270.0), "W")
        self.assertEqual(degrees_to_compass(90.0), "E")
        self.assertEqual(degrees_to_compass(180.0), "S")
        self.assertEqual(degrees_to_compass(0.0), "N")
        self.assertEqual(degrees_to_compass(225.0), "SW")
        self.assertEqual(degrees_to_compass(None), "Calm")

    def test_cds_cads_netcdf_valid_time_expver_lon360_and_missing(self) -> None:
        """Parse CADS-style valid_time + expver + 0..360 lon + NaN cells cleanly."""
        nc_path = self.wind_svc._nc_path("10m", "2023-11-15", "12")
        lats_big = np.linspace(-80.0, 80.0, 41, dtype=np.float32)
        lons_big = np.linspace(0.0, 355.0, 72, dtype=np.float32)
        u_big = np.full((1, 2, 41, 72), np.nan, dtype=np.float32)
        v_big = np.full((1, 2, 41, 72), np.nan, dtype=np.float32)
        # (lat=+20 idx=25, lon=75 idx=15): u=+6, v=+8 -> speed=10.0, from 216.9 deg (SW)
        u_big[0, 0, 25, 15] = 6.0
        v_big[0, 0, 25, 15] = 8.0
        # (lat=-20 idx=15, lon=220 (-140W) idx=44): East trade u=-8, v=0 -> speed=8.0, from 90.0 deg (E)
        u_big[0, 0, 15, 44] = -8.0
        v_big[0, 0, 15, 44] = 0.0
        # Missing cell stays NaN at (lat=+20, lon=220)
        ds2 = xr.Dataset(
            data_vars={
                "u10": (("valid_time", "expver", "latitude", "longitude"), u_big, {"units": "m s**-1"}),
                "v10": (("valid_time", "expver", "latitude", "longitude"), v_big, {"units": "m s**-1"}),
            },
            coords={
                "valid_time": np.array(["2023-11-15T12:00:00"], dtype="datetime64[ns]"),
                "expver": np.array(["0001", "0005"]),
                "latitude": lats_big,
                "longitude": lons_big,
            },
        )
        ds2.to_netcdf(nc_path)

        r_grid = self.client.get("/api/climate/wind/grid?date=2023-11-15&hour=12")
        self.assertEqual(r_grid.status_code, 200)
        g = r_grid.json()
        self.assertEqual(g["lat"][0], 80.0)       # N -> S top-down
        self.assertEqual(g["lon"][0], -180.0)     # normalized -180..+180
        self.assertEqual(g["stats"]["valid_cells"], 2)

        # Point lookup for (20N, 75E) -> 10 m/s from ~216.9°
        v_ind = self.client.get("/api/climate/wind/value?lat=20&lon=75&date=2023-11-15&hour=12").json()
        self.assertFalse(v_ind["missing"])
        self.assertEqual(v_ind["wind_speed_ms"], 10.0)
        self.assertAlmostEqual(v_ind["wind_direction_deg"], 216.9, places=1)
        self.assertEqual(v_ind["compass"], "SW")

        # Point lookup at -140W == +220E -> 8 m/s from 90.0° (E)
        v_pac = self.client.get("/api/climate/wind/value?lat=-20&lon=-140&date=2023-11-15&hour=12").json()
        self.assertEqual(v_pac["wind_speed_ms"], 8.0)
        self.assertEqual(v_pac["wind_direction_deg"], 90.0)
        self.assertEqual(v_pac["compass"], "E")

        # Missing/NaN cell -> missing=True, null values
        v_miss = self.client.get("/api/climate/wind/value?lat=20&lon=-140&date=2023-11-15&hour=12").json()
        self.assertTrue(v_miss["missing"])
        self.assertIsNone(v_miss["wind_speed_ms"])

    def test_unauthenticated_cds_returns_401_without_fake_data(self) -> None:
        with patch.object(self.wind_svc, "has_cds_credentials", return_value=(False, "missing")):
            r = self.client.get("/api/climate/wind/grid?date=2015-11-15&hour=12")
            self.assertEqual(r.status_code, 401)
            self.assertIn("CDS", r.json()["detail"])

        # Future levels explicitly rejected until Phase 4
        r_lvl = self.client.get("/api/climate/wind/grid?date=2015-11-15&hour=12&level=850hPa")
        self.assertEqual(r_lvl.status_code, 404)

    def test_health_capabilities_and_unavailable_route_status(self) -> None:
        health = self.client.get("/api/v1/health")
        self.assertEqual(health.status_code, 200)
        body = health.json()
        self.assertTrue(body["capabilities"]["rainfall"]["implemented"])
        self.assertFalse(body["capabilities"]["postgis"]["implemented"])
        self.assertFalse(body["capabilities"]["era5_10m_wind"]["available"])

        allowed_origin = self.client.get("/api/v1/health", headers={"Origin": "http://localhost:5500"})
        self.assertEqual(allowed_origin.headers.get("access-control-allow-origin"), "http://localhost:5500")
        blocked_origin = self.client.get("/api/v1/health", headers={"Origin": "https://example.invalid"})
        self.assertNotIn("access-control-allow-origin", blocked_origin.headers)

        not_implemented = self.client.get("/api/v1/enso/status")
        self.assertEqual(not_implemented.status_code, 404)
        self.assertEqual(not_implemented.json()["code"], "not_implemented")

    def test_query_validation_uses_consistent_error_code(self) -> None:
        response = self.client.get("/api/climate/wind/value?lat=95&lon=10&date=2023-11-15")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "invalid_request")


if __name__ == "__main__":
    unittest.main()
