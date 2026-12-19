"""Unit and API tests for NOAA OISST v2.1 FastAPI backend."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xarray as xr
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.main import create_app  # noqa: E402
from app.oisst_service import OISSTService  # noqa: E402


class TestOISSTServiceAndApi(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.tmpdir.name) / "cache"
        self.svc = OISSTService(self.cache_dir)
        self.client = TestClient(create_app(service=self.svc))

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_longitude_360_vs_180_and_land_transparency(self) -> None:
        """Both 0..360 and -180..180 NetCDFs normalize to top-down (-180..180) with transparent NaN land."""
        lats = np.array([-45.0, 45.0], dtype=np.float32)  # S -> N
        lons_360 = np.array([10.0, 220.0], dtype=np.float32)  # +10E, -140W
        anom = np.array([[np.nan, -2.5], [3.5, 0.0]], dtype=np.float32)

        nc_path = self.svc._nc_path("2015-11-15")
        ds = xr.Dataset(
            data_vars={"anom": (("lat", "lon"), anom, {"units": "Celsius"})},
            coords={"lat": lats, "lon": lons_360},
            attrs={"title": "NOAA/NCEI Test Final"},
        )
        ds.to_netcdf(nc_path)

        prov_stub = {"status": "final", "date": "2015-11-15"}
        with patch.object(self.svc, "ensure_netcdf", return_value=(nc_path, prov_stub)):
            png_bytes, prov = self.svc.get_layer_png("2015-11-15")
            self.assertEqual(prov["status"], "final")
            img = Image.open(BytesIO(png_bytes))
            rgba = np.asarray(img)
            self.assertEqual(rgba.shape, (2, 2, 4))

            # Normalized rows: row 0 = +45N (top), row 1 = -45S (bottom)
            # Normalized cols: col 0 = -140W (from 220E), col 1 = +10E
            self.assertGreater(rgba[0, 0, 3], 0)
            self.assertGreater(rgba[0, 1, 0], rgba[0, 1, 2])
            self.assertGreater(rgba[1, 0, 2], rgba[1, 0, 0])
            self.assertEqual(int(rgba[1, 1, 3]), 0)

            # Equivalent lookup in -180..180 and 0..360 both hit (-45S, -140W) == -2.5
            r_neg = self.client.get("/api/climate/sst/value?lat=-44.9&lon=-140.0&date=2015-11-15")
            r_360 = self.client.get("/api/climate/sst/value?lat=-44.9&lon=220.0&date=2015-11-15")
            self.assertEqual(r_neg.status_code, 200)
            self.assertEqual(r_360.status_code, 200)
            self.assertEqual(r_neg.json()["value_c"], -2.5)
            self.assertEqual(r_360.json()["value_c"], -2.5)
            self.assertTrue(r_neg.json()["is_ocean"])

            # Land cell returns missing=True and null value_c
            r_land = self.client.get("/api/climate/sst/value?lat=-45.0&lon=10.0&date=2015-11-15")
            self.assertEqual(r_land.status_code, 200)
            body = r_land.json()
            self.assertFalse(body["is_ocean"])
            self.assertTrue(body["missing"])
            self.assertIsNone(body["value_c"])

    def test_invalid_date_rejected_and_metadata_accurate(self) -> None:
        with patch.object(
            self.svc,
            "get_available_dates_catalog",
            return_value={
                "dataset": "NOAA OISST v2.1",
                "variable": "anom",
                "min_date": "1981-09-01",
                "max_date": "2026-11-28",
                "latest_available_date": "2026-11-28",
                "latest_final_date": "2026-11-14",
                "preliminary_dates": ["2026-11-28"],
                "recent_dates": ["2026-11-28"],
                "featured_dates": [],
                "cached_dates": [],
                "upstream_reachable": True,
                "upstream_error": None,
            },
        ):
            meta = self.client.get("/api/climate/sst/metadata")
            self.assertEqual(meta.status_code, 200)
            self.assertIn("1971", meta.json()["climatology_baseline"])
            self.assertEqual(meta.json()["data_kind"], "daily_sst_anomaly")
            self.assertFalse(meta.json()["absolute_sst_available"])

            dates = self.client.get("/api/climate/sst/dates")
            self.assertEqual(dates.status_code, 200)
            self.assertEqual(dates.json()["max_date"], "2026-11-28")

        bad = self.client.get("/api/climate/sst/layer?date=1970-01-01")
        self.assertEqual(bad.status_code, 422)
        self.assertEqual(bad.json()["code"], "invalid_request")

    def test_real_cached_2015_11_15_oisst_grid_if_present(self) -> None:
        real_nc = BACKEND_ROOT / "cache" / "nc" / "oisst-v2.1.2015-11-15.nc"
        if not real_nc.exists():
            self.skipTest("Cached real NOAA 2015-11-15 NetCDF not present.")
        shutil.copy2(real_nc, self.svc._nc_path("2015-11-15"))

        layer = self.client.get("/api/climate/sst/layer?date=2015-11-15")
        self.assertEqual(layer.status_code, 200)
        img = Image.open(BytesIO(layer.content))
        self.assertEqual(img.size, (1440, 720))

        # Nagpur (Maharashtra land) must be transparent/missing
        nagpur = self.client.get("/api/climate/sst/value?lat=21.1458&lon=79.0882&date=2015-11-15").json()
        self.assertFalse(nagpur["is_ocean"])
        self.assertIsNone(nagpur["value_c"])

        # Nino 3.4 ocean must show positive El Nino anomaly
        nino = self.client.get("/api/climate/sst/value?lat=0.0&lon=-140.0&date=2015-11-15").json()
        self.assertTrue(nino["is_ocean"])
        self.assertGreater(nino["value_c"], 3.0)


if __name__ == "__main__":
    unittest.main()
