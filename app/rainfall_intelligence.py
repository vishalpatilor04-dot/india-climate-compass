"""Point-based historical rainfall intelligence over verified IMD grid cells."""
from __future__ import annotations

from datetime import date, timedelta
from copy import deepcopy
from pathlib import Path
from typing import Literal

import numpy as np

from .imd_rainfall_archive import ArchiveError, IMDRainfallArchive
from .imd_rainfall_service import RainfallDateUnavailableError

Period = Literal["monthly", "jjas", "annual"]
REFERENCE_START = 1991
REFERENCE_END = 2020
MIN_NORMAL_FRACTION = 0.8
SOURCE_NAME = "IMD daily gridded rainfall 0.25 degree"


def calculate_departure(actual: float | None, normal: float | None) -> tuple[float | None, float | None, str | None]:
    """Return absolute mm and percent departure, safely handling missing/zero normals."""
    if actual is None or normal is None or not np.isfinite(actual) or not np.isfinite(normal):
        return None, None, "actual or normal unavailable"
    absolute = float(actual - normal)
    if normal == 0:
        return absolute, None, "normal is zero"
    return absolute, absolute / float(normal) * 100.0, None


def rainfall_band(percentage_departure: float | None) -> str:
    """Transparent internal ±20% band; not an official IMD classification."""
    if percentage_departure is None or not np.isfinite(percentage_departure):
        return "unavailable"
    if percentage_departure < -20:
        return "below_reference"
    if percentage_departure > 20:
        return "above_reference"
    return "within_reference_band"


class RainfallRequestError(ValueError):
    pass


class RainfallUnavailableError(LookupError):
    pass


class RainfallIntelligenceService:
    """Builds like-for-like comparisons at a single verified grid point."""

    def __init__(self, archive: IMDRainfallArchive):
        self.archive = archive
        self._normal_cache: dict[Period, dict] = {}
        self._enso_monsoon_cache: dict[tuple[int, int], dict] = {}
        self._trend_cache: dict[tuple, dict] = {}

    def enso_jjas_relationship(self, roni_rows: list[dict]) -> dict:
        """Descriptive IMD archive-grid JJAS comparison paired with CPC JAS RONI.

        The spatial summary uses a cosine-latitude weighted mean across reference
        grid cells. It is neither an official all-India rainfall index nor a
        causal/forecast relationship.
        """
        key = (1991, 2024)
        if key in self._enso_monsoon_cache:
            return self._enso_monsoon_cache[key]
        try:
            normal = self.archive.normal(1991, 2020, period="jjas", minimum_year_fraction=0.8)
            reference_ds = self.archive.open_year(2020)
        except Exception as exc:
            raise RainfallUnavailableError(f"IMD JJAS relationship unavailable: {exc}") from exc
        normal_grid = np.ma.array(normal["values_mm"])
        normal_mask = np.ma.getmaskarray(normal_grid)
        lats = np.asarray(reference_ds.metadata.latitude, dtype=float)
        weights = np.broadcast_to(np.cos(np.deg2rad(lats))[:, None], normal_grid.shape)
        valid_reference = ~normal_mask
        cell_count = int(valid_reference.sum())
        if not cell_count:
            raise RainfallUnavailableError("No valid grid cells in the 1991–2020 JJAS reference normal")
        denominator = float(weights[valid_reference].sum())
        normal_mean = float(np.sum(normal_grid.data[valid_reference] * weights[valid_reference]) / denominator)
        roni_by_year = {int(row["year"]): row for row in roni_rows if row.get("season") == "JAS"}
        years = []
        for year in range(1991, 2025):
            if self.archive.entries.get(year, {}).get("status") != "verified":
                years.append({"year": year, "available": False, "reason": "No verified IMD file for year"})
                continue
            try:
                ds = self.archive.open_year(year)
                if not np.array_equal(np.asarray(ds.metadata.latitude), lats) or not np.array_equal(np.asarray(ds.metadata.longitude), np.asarray(reference_ds.metadata.longitude)):
                    raise RainfallUnavailableError(f"IMD coordinates differ from reference grid in {year}")
                actual = self.archive.aggregate(date(year, 6, 1), date(year, 9, 30))
            except Exception as exc:
                years.append({"year": year, "available": False, "reason": str(exc)})
                continue
            grid = np.ma.array(actual["values"])
            good = valid_reference & ~np.ma.getmaskarray(grid)
            coverage = int(good.sum()) / cell_count
            if coverage < 0.90:
                years.append({"year": year, "available": False, "coverage_fraction": round(coverage, 4), "reason": "Less than 90% of reference-valid cells have complete JJAS data"})
                continue
            year_weights = weights[good]
            actual_mean = float(np.sum(grid.data[good] * year_weights) / year_weights.sum())
            index = roni_by_year.get(year)
            years.append({"year": year, "available": True, "rainfall_mm": round(actual_mean, 2),
                          "normal_mm": round(normal_mean, 2), "departure_mm": round(actual_mean - normal_mean, 2),
                          "coverage_fraction": round(coverage, 4), "valid_grid_cell_count": int(good.sum()),
                          "roni_jas_c": index.get("anomaly_c") if index else None,
                          "enso_phase": index.get("phase") if index else None})
        paired = [r for r in years if r.get("available") and r.get("roni_jas_c") is not None]
        correlation = None
        if len(paired) >= 3:
            x = np.asarray([r["roni_jas_c"] for r in paired], dtype=float)
            y = np.asarray([r["departure_mm"] for r in paired], dtype=float)
            if np.std(x) > 0 and np.std(y) > 0:
                correlation = float(np.corrcoef(x, y)[0, 1])
        payload = {"source": {"dataset": SOURCE_NAME, "units": "mm", "resolution_degrees": 0.25,
                              "verified_years": list(self.archive.available_verified_years)},
                   "reference": {"years": [1991, 2020], "normal_mm": round(normal_mean, 2),
                                 "normal_type": "application-calculated weighted summary of per-cell IMD JJAS normals; not an official IMD all-India normal",
                                 "valid_reference_cells": cell_count, "minimum_year_fraction_per_cell": 0.8},
                   "methodology": {"rainfall": "JJAS total per grid cell; cosine-latitude weighted summary across cells with valid 1991–2020 cell normals",
                                   "year_threshold": "at least 90% of reference-valid cells must have complete JJAS data",
                                   "enso_pairing": "CPC RONI JAS three-month season for the same calendar year",
                                   "limitations": ["Descriptive association only; correlation does not establish causation", "Not a forecast", "Spatial summary is not an official IMD all-India rainfall index", "El Niño does not guarantee deficient rainfall in every region or year"]},
                   "paired_year_count": len(paired), "pearson_r_descriptive": correlation, "years": years}
        self._enso_monsoon_cache[key] = payload
        return payload

    @staticmethod
    def _validate_period(period: str, month: int | None) -> Period:
        if period not in {"monthly", "jjas", "annual"}:
            raise RainfallRequestError("period must be monthly, jjas, or annual")
        if period == "monthly" and (month is None or not 1 <= month <= 12):
            raise RainfallRequestError("monthly period requires month in 1..12")
        if period != "monthly" and month is not None:
            raise RainfallRequestError("month is only valid for a monthly period")
        return period  # type: ignore[return-value]

    @staticmethod
    def _period_dates(year: int, period: Period, month: int | None) -> tuple[date, date]:
        if period == "annual":
            return date(year, 1, 1), date(year, 12, 31)
        if period == "jjas":
            return date(year, 6, 1), date(year, 9, 30)
        assert month is not None
        start = date(year, month, 1)
        end = date(year + (month == 12), 1 if month == 12 else month + 1, 1) - timedelta(days=1)
        return start, end

    def _cell(self, latitude: float, longitude: float, year: int) -> tuple[int, int, dict]:
        try:
            ds = self.archive.open_year(year)
        except ArchiveError as exc:
            raise RainfallUnavailableError(str(exc)) from exc
        # A masked rainfall value is still a valid spatial lookup; coordinates are
        # taken from the validated grid and the observation is not used here.
        obs = ds.query_grid_cell(latitude, longitude, date(year, 1, 1), method="nearest")
        row = int(np.argmin(np.abs(np.asarray(ds.metadata.latitude) - obs.grid_latitude)))
        col = int(np.argmin(np.abs(np.asarray(ds.metadata.longitude) - obs.grid_longitude)))
        return row, col, {
            "requested_latitude": obs.requested_latitude,
            "requested_longitude": obs.requested_longitude,
            "latitude": obs.grid_latitude,
            "longitude": obs.grid_longitude,
            "lookup_method": obs.lookup_method,
            "distance_km": obs.distance_km,
            "resolution_degrees": [ds.metadata.latitude_step_degrees, ds.metadata.longitude_step_degrees],
        }

    def _source(self, years: list[int]) -> dict:
        records = []
        for year in sorted(set(years)):
            entry = self.archive.entries.get(year, {})
            if entry.get("status") == "verified":
                records.append({"year": year, "filename": entry.get("filename"), "sha256": entry.get("sha256")})
        covered = [record["year"] for record in records]
        return {"dataset": SOURCE_NAME, "variable": "RAINFALL", "units": "mm", "spatial_resolution_degrees": 0.25, "source_url": self.archive.manifest.get("source_url"), "date_coverage_envelope": [f"{min(covered)}-01-01", f"{max(covered)}-12-31"] if covered else None, "available_years": covered, "files": records}

    def _normal(self, period: Period) -> dict:
        if period not in self._normal_cache:
            try:
                self._normal_cache[period] = self.archive.normal(
                    REFERENCE_START, REFERENCE_END, period=period,
                    minimum_year_fraction=MIN_NORMAL_FRACTION,
                )
            except ArchiveError as exc:
                raise RainfallUnavailableError(str(exc)) from exc
        return self._normal_cache[period]

    @staticmethod
    def _scalar(value) -> float | None:
        if np.ma.is_masked(value) or not np.isfinite(float(value)):
            return None
        return float(value)

    def _period_value(self, row: int, col: int, year: int, period: Period, month: int | None) -> dict:
        start, end = self._period_dates(year, period, month)
        result = self.archive.aggregate(start, end, cell=(row, col), statistic="total")
        return {"value": self._scalar(result["values"]), "units": "mm", "start": start.isoformat(), "end": end.isoformat(), "valid_days": result["valid_days"], "expected_days": result["expected_days"], "missing_dates": [d.isoformat() for d in result["missing_dates"]], "complete": result["complete"]}

    def historical(self, latitude: float, longitude: float, year: int, *, period: str, month: int | None = None, statistic: str = "total") -> dict:
        normalized = self._validate_period(period, month)
        if statistic not in {"total", "mean_daily"}:
            raise RainfallRequestError("statistic must be total or mean_daily")
        row, col, grid = self._cell(latitude, longitude, year)
        result = self._period_value(row, col, year, normalized, month)
        if statistic == "mean_daily":
            if result["value"] is not None:
                result["value"] /= result["valid_days"] or 1
            result["units"] = "mm/day"
            result["method"] = "period total divided by valid observed days; incompleteness is reported separately"
        return {"query": {"kind": "historical", "year": year, "period": normalized, "month": month}, "grid_cell": grid, "actual": result, "normal": None, "departure": None, "completeness": {"complete": result["complete"], "valid_days": result["valid_days"], "expected_days": result["expected_days"], "missing_dates": result["missing_dates"]}, "source": self._source([year]), "methodology": {"aggregation": "sum of daily grid-cell rainfall; no spatial averaging" if statistic == "total" else result["method"]}}

    def daily(self, latitude: float, longitude: float, observation_date: date | str) -> dict:
        try:
            day = date.fromisoformat(observation_date) if isinstance(observation_date, str) else observation_date
        except ValueError as exc:
            raise RainfallRequestError("date must be ISO YYYY-MM-DD") from exc
        try:
            observation = self.archive.query_grid_cell(latitude, longitude, day, lookup="nearest")
        except (ArchiveError, RainfallDateUnavailableError) as exc:
            raise RainfallUnavailableError(str(exc)) from exc
        missing_dates = [day.isoformat()] if observation.is_missing else []
        valid_days = 0 if observation.is_missing else 1
        return {"query": {"kind": "daily", "date": day.isoformat()}, "grid_cell": {"requested_latitude": observation.requested_latitude, "requested_longitude": observation.requested_longitude, "latitude": observation.grid_latitude, "longitude": observation.grid_longitude, "lookup_method": observation.lookup_method, "distance_km": observation.distance_km, "resolution_degrees": [0.25, 0.25]}, "actual": {"value": observation.rainfall_mm, "units": "mm", "start": day.isoformat(), "end": day.isoformat(), "valid_days": valid_days, "expected_days": 1, "missing_dates": missing_dates, "complete": not observation.is_missing}, "normal": None, "departure": None, "completeness": {"complete": not observation.is_missing, "valid_days": valid_days, "expected_days": 1, "missing_dates": missing_dates}, "source": self._source([day.year]), "methodology": {"aggregation": "daily IMD grid-cell observation; no spatial averaging"}}

    def normal(self, latitude: float, longitude: float, *, period: str, month: int | None = None) -> dict:
        normalized = self._validate_period(period, month)
        row, col, grid = self._cell(latitude, longitude, REFERENCE_END)
        data = self._normal(normalized)
        value_array = data["values_mm"]
        count_array = data["valid_year_count_by_cell"]
        if normalized == "monthly":
            assert month is not None
            value = value_array[month - 1][row, col]
            count = count_array[month - 1, row, col]
        else:
            value = value_array[row, col]
            count = count_array[row, col]
        scalar = self._scalar(value)
        years = data["valid_years"]
        return {"query": {"kind": "normal", "period": normalized, "month": month, "reference_period": [REFERENCE_START, REFERENCE_END]}, "grid_cell": grid, "actual": None, "normal": {"value": scalar, "units": "mm", "reference_period": [REFERENCE_START, REFERENCE_END], "available_year_count": len(years), "valid_year_count": int(count), "minimum_valid_years": data["minimum_years_per_cell"], "completeness_threshold": data["year_fraction_threshold"], "method": data["method"]}, "departure": None, "completeness": {"valid_year_count": int(count), "minimum_valid_years": data["minimum_years_per_cell"]}, "source": self._source(years), "methodology": {"normal": data["method"]}}

    def anomaly(self, latitude: float, longitude: float, year: int, *, period: str, month: int | None = None) -> dict:
        normalized = self._validate_period(period, month)
        row, col, grid = self._cell(latitude, longitude, year)
        actual = self._period_value(row, col, year, normalized, month)
        normal_payload = self.normal(latitude, longitude, period=normalized, month=month)
        normal = normal_payload["normal"]
        actual_value, normal_value = actual["value"], normal["value"]
        absolute, percentage, reason = calculate_departure(actual_value, normal_value)
        return {"query": {"kind": "anomaly", "year": year, "period": normalized, "month": month, "reference_period": [REFERENCE_START, REFERENCE_END]}, "grid_cell": grid, "actual": actual, "normal": normal, "departure": {"absolute_mm": absolute, "percentage": percentage, "percentage_unavailable_reason": reason}, "completeness": {"actual_complete": actual["complete"], "actual_valid_days": actual["valid_days"], "actual_expected_days": actual["expected_days"], "normal_valid_year_count": normal["valid_year_count"], "normal_minimum_valid_years": normal["minimum_valid_years"]}, "source": self._source([year] + list(range(REFERENCE_START, REFERENCE_END + 1))), "methodology": {"comparison": "matched period only", "absolute_departure": "actual rainfall minus reference-period normal", "percentage_departure": "(actual - normal) / normal × 100; omitted when normal is zero or unavailable"}}

    def compare(self, latitude: float, longitude: float, year: int, comparison_year: int, *, period: str, month: int | None = None) -> dict:
        normalized = self._validate_period(period, month)
        row, col, grid = self._cell(latitude, longitude, year)
        actual = self._period_value(row, col, year, normalized, month)
        comparison = self._period_value(row, col, comparison_year, normalized, month)
        difference, pct, reason = calculate_departure(actual["value"], comparison["value"])
        return {"query": {"kind": "comparison", "period": normalized, "month": month, "years": [year, comparison_year]}, "grid_cell": grid, "actual": actual, "comparison": {"year": comparison_year, **comparison}, "normal": None, "departure": {"absolute_mm": difference, "percentage": pct, "percentage_unavailable_reason": reason}, "completeness": {"actual_complete": actual["complete"], "comparison_complete": comparison["complete"]}, "source": self._source([year, comparison_year]), "methodology": {"comparison": "same calendar month, JJAS season, or annual period in both years"}}

    def trend(self, latitude: float, longitude: float, *, period: str, month: int | None = None, start_year: int = 1991, end_year: int = 2024, rolling_window: int = 5) -> dict:
        normalized = self._validate_period(period, month)
        if start_year > end_year or start_year < 1991 or end_year > 2024:
            raise RainfallRequestError("trend year interval must be within 1991..2024 and ordered")
        if rolling_window < 2 or rolling_window > end_year - start_year + 1:
            raise RainfallRequestError("rolling_window must be between 2 and interval length")
        cache_key = (round(float(latitude), 6), round(float(longitude), 6), normalized, month, start_year, end_year,
                     rolling_window, self.archive.available_verified_years)
        if cache_key in self._trend_cache:
            return deepcopy(self._trend_cache[cache_key])
        reference_year = next((y for y in range(start_year, end_year + 1) if self.archive.entries.get(y, {}).get("status") == "verified"), None)
        if reference_year is None:
            raise RainfallUnavailableError("No verified years in the requested trend interval")
        row, col, grid = self._cell(latitude, longitude, reference_year)
        records = []
        for year in range(start_year, end_year + 1):
            if self.archive.entries.get(year, {}).get("status") != "verified":
                records.append({"year": year, "value": None, "complete": False})
                continue
            result = self._period_value(row, col, year, normalized, month)
            records.append({"year": year, "value": result["value"] if result["complete"] else None, "complete": result["complete"]})
        valid = [(r["year"], r["value"]) for r in records if r["value"] is not None]
        if len(valid) < 3:
            raise RainfallUnavailableError("At least three complete years are required for a descriptive linear trend")
        x = np.asarray([p[0] for p in valid], dtype=float)
        y = np.asarray([p[1] for p in valid], dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        fitted = slope * x + intercept
        ss_total = float(np.sum((y - y.mean()) ** 2))
        r_squared = 1.0 - float(np.sum((y - fitted) ** 2)) / ss_total if ss_total > 0 else None
        sd = float(np.std(y, ddof=1)) if len(y) > 1 else None
        mean = float(y.mean())
        rolling = []
        for i in range(rolling_window - 1, len(records)):
            chunk = records[i - rolling_window + 1:i + 1]
            if all(item["value"] is not None for item in chunk) and [v["year"] for v in chunk] == list(range(chunk[0]["year"], chunk[-1]["year"] + 1)):
                rolling.append({"start_year": chunk[0]["year"], "end_year": chunk[-1]["year"], "value": float(np.mean([v["value"] for v in chunk])), "units": "mm"})
        result = {"query": {"kind": "trend", "period": normalized, "month": month, "years": [start_year, end_year]}, "grid_cell": grid, "actual": None, "normal": None, "departure": None, "completeness": {"valid_year_count": len(valid), "expected_year_count": end_year - start_year + 1, "missing_years": [r["year"] for r in records if not r["complete"]]}, "source": self._source([year for year, _ in valid]), "methodology": {"trend": "ordinary least squares on complete annual period totals; descriptive only; no significance test performed", "rolling_average": f"trailing arithmetic mean over {rolling_window} consecutive complete calendar years", "variability": "sample standard deviation (ddof=1); coefficient of variation omitted when mean is zero"}, "trend": {"slope_mm_per_year": float(slope), "r_squared": r_squared, "interannual_sample_sd_mm": sd, "coefficient_of_variation_percent": (sd / mean * 100) if sd is not None and mean != 0 else None, "valid_year_count": len(valid), "annual_values": records, "rolling_averages": rolling}}
        self._trend_cache[cache_key] = deepcopy(result)
        return result

    def risk(self, latitude: float, longitude: float, year: int, *, period: str, month: int | None = None) -> dict:
        payload = self.anomaly(latitude, longitude, year, period=period, month=month)
        pct = payload["departure"]["percentage"]
        category = rainfall_band(pct)
        payload["query"]["kind"] = "internal_rainfall_indicator"
        payload["indicator"] = {"category": category, "thresholds": {"below_reference": "percentage departure < -20%", "within_reference_band": "-20% through +20%, inclusive", "above_reference": "percentage departure > +20%"}, "reference_period": [REFERENCE_START, REFERENCE_END], "method": "same-period departure from app-defined 1991–2020 normal", "official_status": "internal indicator; not an IMD drought/excess declaration", "limitations": ["grid-cell rainfall only", "rainfall alone does not establish agricultural damage", "percentage unavailable when normal is zero or incomplete"]}
        return payload
