from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from datetime import date, datetime, time, timedelta
from pathlib import Path

import netCDF4
import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.imd_rainfall_service import (  # noqa: E402
    IMDRainfallDataset,
    RainfallCoordinateError,
    RainfallDatasetError,
)


def _write_fixture(
    path: Path,
    dates: list[date],
    values: np.ndarray,
    *,
    latitude: tuple[float, ...] = (0.0, 0.25),
    longitude: tuple[float, ...] = (70.0, 70.25),
    units: str = "mm",
) -> Path:
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as dataset:
        dataset.createDimension("TIME", len(dates))
        dataset.createDimension("LATITUDE", len(latitude))
        dataset.createDimension("LONGITUDE", len(longitude))
        time_var = dataset.createVariable("TIME", "f8", ("TIME",))
        time_var.units = "days since 1900-12-31 00:00:00"
        time_var.calendar = "GREGORIAN"
        time_var[:] = netCDF4.date2num(
            [datetime.combine(day, time()) for day in dates],
            time_var.units,
            calendar=time_var.calendar,
        )
        lat_var = dataset.createVariable("LATITUDE", "f8", ("LATITUDE",))
        lat_var.units = "degrees_north"
        lat_var[:] = latitude
        lon_var = dataset.createVariable("LONGITUDE", "f8", ("LONGITUDE",))
        lon_var.units = "degrees_east"
        lon_var[:] = longitude
        rain = dataset.createVariable(
            "RAINFALL", "f4", ("TIME", "LATITUDE", "LONGITUDE"), fill_value=-999.0
        )
        rain.units = units
        rain.missing_value = -999.0
        rain[:] = values
    return path


class TestSyntheticRainfallFixtures(unittest.TestCase):
    """Small synthetic NetCDF fixtures cover edge cases; these are not real data."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _open(self, name: str, dates: list[date], values: np.ndarray, **kwargs) -> IMDRainfallDataset:
        path = _write_fixture(self.root / name, dates, values, **kwargs)
        return IMDRainfallDataset.open(path, contract=None)

    def test_fill_value_is_masked_but_true_zero_is_retained(self) -> None:
        dates = [date(2024, 1, 1), date(2024, 1, 2)]
        values = np.ones((2, 2, 2), dtype=np.float32)
        values[0, 0, 0] = -999.0
        values[0, 0, 1] = 0.0
        dataset = self._open("missing-zero.nc", dates, values)
        first = dataset.daily_rainfall(dates[0]).values_mm
        self.assertTrue(np.ma.is_masked(first[0, 0]))
        self.assertEqual(float(first[0, 1]), 0.0)
        jan_partial = dataset.monthly_rainfall(2024, 1, allow_incomplete=True)
        self.assertEqual(int(jan_partial.valid_day_count[0, 0]), 1)
        self.assertEqual(float(jan_partial.completeness_fraction_by_cell[0, 0]), 1 / 31)
        self.assertFalse(bool(jan_partial.complete_cells[0, 0]))

    def test_month_total_mean_and_incomplete_month_are_explicit(self) -> None:
        dates = [date(2024, 1, 1) + timedelta(days=offset) for offset in range(30)]
        values = np.ones((30, 2, 2), dtype=np.float32)
        dataset = self._open("partial-january.nc", dates, values)
        result = dataset.monthly_rainfall(2024, 1)
        self.assertFalse(result.period_is_complete)
        self.assertEqual(result.expected_day_count, 31)
        self.assertEqual(result.dates_present, 30)
        self.assertEqual(result.missing_dates, (date(2024, 1, 31),))
        self.assertTrue(np.ma.is_masked(result.values_mm[0, 0]))
        annual = dataset.annual_rainfall(2024)
        self.assertFalse(annual.period_is_complete)
        self.assertTrue(np.ma.is_masked(annual.values_mm[0, 0]))
        partial = dataset.monthly_rainfall(2024, 1, allow_incomplete=True)
        self.assertFalse(partial.period_is_complete)
        self.assertAlmostEqual(float(partial.values_mm[0, 0]), 30.0)
        average = dataset.monthly_rainfall(2024, 1, statistic="mean_daily", allow_incomplete=True)
        self.assertAlmostEqual(float(average.values_mm[0, 0]), 1.0)
        self.assertEqual(average.units, "mm/day")

    def test_leap_year_month_annual_and_monsoon_period_lengths(self) -> None:
        dates = [date(2024, 1, 1) + timedelta(days=offset) for offset in range(366)]
        values = np.ones((366, 2, 2), dtype=np.float32)
        dataset = self._open("leap-2024.nc", dates, values)
        february = dataset.monthly_rainfall(2024, 2)
        annual = dataset.annual_rainfall(2024)
        monsoon = dataset.monsoon_rainfall(2024)
        self.assertTrue(february.period_is_complete)
        self.assertEqual(february.expected_day_count, 29)
        self.assertEqual(float(february.values_mm[0, 0]), 29.0)
        self.assertTrue(annual.period_is_complete)
        self.assertEqual(annual.expected_day_count, 366)
        self.assertEqual(float(annual.values_mm[0, 0]), 366.0)
        self.assertTrue(monsoon.period_is_complete)
        self.assertEqual(monsoon.expected_day_count, 122)
        self.assertEqual(float(monsoon.values_mm[0, 0]), 122.0)

    def test_missing_monsoon_day_is_not_reported_as_complete(self) -> None:
        dates = [date(2024, 1, 1) + timedelta(days=offset) for offset in range(366) if offset != 152]
        values = np.ones((len(dates), 2, 2), dtype=np.float32)
        dataset = self._open("missing-monsoon-day.nc", dates, values)
        monsoon = dataset.monsoon_rainfall(2024)
        self.assertFalse(monsoon.period_is_complete)
        self.assertIn(date(2024, 6, 1), monsoon.missing_dates)
        self.assertTrue(np.ma.is_masked(monsoon.values_mm[0, 0]))

    def test_duplicate_dates_and_invalid_coordinates_are_rejected(self) -> None:
        repeated = [date(2024, 1, 1), date(2024, 1, 1)]
        with self.assertRaises(RainfallDatasetError):
            self._open("duplicate.nc", repeated, np.ones((2, 2, 2), dtype=np.float32))
        dataset = self._open("valid.nc", [date(2024, 1, 1)], np.ones((1, 2, 2), dtype=np.float32))
        for lat, lon in ((91, 70), (0, 361), (float("nan"), 70), (0, 69)):
            with self.subTest(lat=lat, lon=lon), self.assertRaises(RainfallCoordinateError):
                dataset.query_grid_cell(lat, lon, date(2024, 1, 1))

    def test_exact_nearest_and_exact_only_lookups_are_identified(self) -> None:
        dataset = self._open("query.nc", [date(2024, 1, 1)], np.ones((1, 2, 2), dtype=np.float32))
        exact = dataset.query_grid_cell(0.25, 70.25, "2024-01-01")
        nearest = dataset.query_grid_cell(0.20, 70.20, "2024-01-01")
        self.assertEqual(exact.lookup_method, "exact")
        self.assertEqual(exact.rainfall_mm, 1.0)
        self.assertEqual(nearest.lookup_method, "nearest")
        self.assertAlmostEqual(nearest.grid_latitude, 0.25)
        with self.assertRaises(RainfallCoordinateError):
            dataset.query_grid_cell(0.20, 70.20, "2024-01-01", method="exact")

    def test_multifile_missing_year_overlaps_and_grid_mismatch(self) -> None:
        first = _write_fixture(self.root / "2020.nc", [date(2020, 1, 1)], np.ones((1, 2, 2)))
        last = _write_fixture(self.root / "2022.nc", [date(2022, 1, 1)], np.ones((1, 2, 2)))
        sparse = IMDRainfallDataset.open([first, last], contract=None)
        self.assertEqual(sparse.metadata.missing_years, (2021,))
        self.assertTrue(sparse.metadata.missing_dates)

        overlap = _write_fixture(self.root / "overlap.nc", [date(2020, 1, 1), date(2020, 1, 2)], np.ones((2, 2, 2)))
        second = _write_fixture(self.root / "second.nc", [date(2020, 1, 2)], np.ones((1, 2, 2)))
        with self.assertRaises(RainfallDatasetError):
            IMDRainfallDataset.open([overlap, second], contract=None)

        bad_grid = _write_fixture(
            self.root / "bad-grid.nc", [date(2020, 1, 3)], np.ones((1, 2, 2)), latitude=(0.0, 0.5)
        )
        with self.assertRaises(RainfallDatasetError):
            IMDRainfallDataset.open([first, bad_grid], contract=None)

    def test_units_and_noncanonical_values_are_rejected(self) -> None:
        day = [date(2024, 1, 1)]
        wrong_units = _write_fixture(self.root / "wrong-units.nc", day, np.ones((1, 2, 2)), units="inches")
        with self.assertRaises(RainfallDatasetError):
            IMDRainfallDataset.open(wrong_units, contract=None)
        negative = np.full((1, 2, 2), 1.0, dtype=np.float32)
        negative[0, 0, 0] = -5.0
        path = _write_fixture(self.root / "negative.nc", day, negative)
        with self.assertRaises(RainfallDatasetError):
            IMDRainfallDataset.open(path, contract=None)


class TestRealIMD2024File(unittest.TestCase):
    """Checks below use the actual Phase 2B downloaded source file, not fixtures."""

    @classmethod
    def setUpClass(cls) -> None:
        manifest_path = PROJECT_ROOT / "docs" / "phase2b-download-manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cls.record = next(item for item in manifest["downloads"] if item["dataset"].startswith("IMD daily gridded"))
        cls.path = Path(manifest["storage_directory"]) / cls.record["filename"]
        if not cls.path.is_file():
            raise unittest.SkipTest(f"Actual Phase 2B sample is not present at {cls.path}")
        digest = hashlib.sha256(cls.path.read_bytes()).hexdigest()
        if digest != cls.record["sha256"]:
            raise AssertionError(f"2024 source checksum mismatch: {digest}")
        cls.dataset = IMDRainfallDataset.open(cls.path)

    def test_manifest_checksum_and_actual_source_metadata(self) -> None:
        self.assertEqual(self.dataset.values_mm.shape, (366, 129, 135))
        self.assertEqual(self.dataset.metadata.variable, "RAINFALL")
        self.assertEqual(self.dataset.metadata.units, "mm")
        self.assertEqual(self.dataset.metadata.time_units, "days since 1900-12-31 00:00:00")
        self.assertEqual(self.dataset.metadata.calendar.upper(), "GREGORIAN")
        self.assertEqual(self.dataset.metadata.date_start, date(2024, 1, 1))
        self.assertEqual(self.dataset.metadata.date_end, date(2024, 12, 31))
        self.assertEqual(self.dataset.metadata.latitude_step_degrees, 0.25)
        self.assertEqual(self.dataset.metadata.longitude_step_degrees, 0.25)
        self.assertEqual((self.dataset.latitude[0], self.dataset.latitude[-1]), (6.5, 38.5))
        self.assertEqual((self.dataset.longitude[0], self.dataset.longitude[-1]), (66.5, 100.0))
        self.assertEqual(self.dataset.metadata.source_files[0].sha256, self.record["sha256"])
        self.assertEqual(self.dataset.metadata.source_files[0].file_format, "NETCDF3_CLASSIC")
        self.assertFalse(self.dataset.metadata.missing_dates)

    def test_actual_fill_value_zeros_and_known_grid_samples(self) -> None:
        values = self.dataset.values_mm
        self.assertTrue(np.any(np.ma.getmaskarray(values)))
        self.assertGreater(values.count(), 0)
        self.assertFalse(np.any(values.compressed() == -999.0))
        self.assertTrue(np.any(values.compressed() == 0.0))

        point = self.dataset.query_grid_cell(21.25, 79.0, "2024-06-15")
        self.assertEqual(point.lookup_method, "exact")
        self.assertAlmostEqual(point.rainfall_mm, 0.1869479, places=6)
        nearest = self.dataset.query_grid_cell(21.1458, 79.0882, "2024-06-01")
        self.assertEqual(nearest.lookup_method, "nearest")
        self.assertEqual((nearest.grid_latitude, nearest.grid_longitude), (21.25, 79.0))
        self.assertEqual(nearest.rainfall_mm, 0.0)

    def test_actual_period_aggregations_at_verified_grid_cell(self) -> None:
        row, col = 59, 50  # LATITUDE=21.25N, LONGITUDE=79.0E from this file's coordinate arrays.
        june = self.dataset.monthly_rainfall(2024, 6)
        annual = self.dataset.annual_rainfall(2024)
        monsoon = self.dataset.monsoon_rainfall(2024)
        june_mean = self.dataset.monthly_rainfall(2024, 6, statistic="mean_daily")
        self.assertTrue(june.period_is_complete)
        self.assertAlmostEqual(float(june.values_mm[row, col]), 148.6291, places=4)
        self.assertAlmostEqual(float(annual.values_mm[row, col]), 1340.0745, places=4)
        self.assertAlmostEqual(float(monsoon.values_mm[row, col]), 1136.1173, places=4)
        self.assertAlmostEqual(float(june_mean.values_mm[row, col]), 148.6291 / 30, places=5)


if __name__ == "__main__":
    unittest.main()
