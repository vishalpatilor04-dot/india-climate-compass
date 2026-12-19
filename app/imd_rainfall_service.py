"""Validated reader and aggregations for IMD daily 0.25-degree rainfall.

The canonical grid contract is based on the acquired 2024 IMD NetCDF recorded
in docs/phase2b-download-manifest.json. No administrative polygons or spatial
averages are inferred here.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal, Sequence

import netCDF4
import numpy as np


class RainfallDatasetError(ValueError):
    """Raised when a source file does not meet the validated IMD data contract."""


class RainfallDateUnavailableError(KeyError):
    """Raised when the requested date is not present in the loaded files."""


class RainfallCoordinateError(ValueError):
    """Raised when a coordinate is invalid or outside the grid extent."""


@dataclass(frozen=True)
class GridContract:
    time_dimension: str = "TIME"
    latitude_dimension: str = "LATITUDE"
    longitude_dimension: str = "LONGITUDE"
    time_variable: str = "TIME"
    latitude_variable: str = "LATITUDE"
    longitude_variable: str = "LONGITUDE"
    rainfall_variable: str = "RAINFALL"
    units: str = "mm"
    time_units: str = "days since 1900-12-31 00:00:00"
    calendar: str = "GREGORIAN"
    missing_value: float = -999.0
    grid_step_degrees: float = 0.25
    latitude_count: int = 129
    longitude_count: int = 135
    latitude_first: float = 6.5
    latitude_last: float = 38.5
    longitude_first: float = 66.5
    longitude_last: float = 100.0


IMD_RAINFALL_025_CONTRACT = GridContract()


@dataclass(frozen=True)
class SourceFileMetadata:
    path: str
    sha256: str
    file_format: str
    time_units: str
    calendar: str
    dimensions: dict[str, int]
    missing_markers: tuple[float, ...]
    masked_value_count: int
    variable_attributes: dict[str, object]
    global_attributes: dict[str, object]
    source_history: str | None


@dataclass(frozen=True)
class RainfallMetadata:
    source: str
    variable: str
    units: str
    dates: tuple[date, ...]
    latitude: tuple[float, ...]
    longitude: tuple[float, ...]
    latitude_step_degrees: float
    longitude_step_degrees: float
    time_units: str
    calendar: str
    source_files: tuple[SourceFileMetadata, ...]
    missing_dates: tuple[date, ...]
    missing_years: tuple[int, ...]

    @property
    def date_start(self) -> date:
        return self.dates[0]

    @property
    def date_end(self) -> date:
        return self.dates[-1]


@dataclass(frozen=True)
class RainfallDailyGrid:
    day: date
    values_mm: np.ma.MaskedArray
    units: str
    source: str
    dataset_date_start: date
    dataset_date_end: date


@dataclass(frozen=True)
class GridCellObservation:
    requested_latitude: float
    requested_longitude: float
    grid_latitude: float
    grid_longitude: float
    lookup_method: Literal["exact", "nearest"]
    distance_km: float
    day: date
    rainfall_mm: float | None
    is_missing: bool
    units: str
    source: str
    dataset_date_start: date
    dataset_date_end: date


@dataclass(frozen=True)
class RainfallAggregation:
    period_start: date
    period_end: date
    statistic: Literal["total", "mean_daily"]
    units: str
    values_mm: np.ma.MaskedArray
    valid_day_count: np.ndarray
    expected_day_count: int
    dates_present: int
    missing_dates: tuple[date, ...]
    period_is_complete: bool

    @property
    def complete_cells(self) -> np.ndarray:
        """Per-cell completeness; period_is_complete describes time-axis coverage."""
        return (self.valid_day_count == self.expected_day_count) & self.period_is_complete

    @property
    def completeness_fraction_by_cell(self) -> np.ndarray:
        if self.expected_day_count == 0:
            return np.zeros(self.valid_day_count.shape, dtype=np.float64)
        return self.valid_day_count.astype(np.float64) / self.expected_day_count


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_axis(values: np.ndarray, name: str) -> float:
    if values.ndim != 1 or values.size < 2:
        raise RainfallDatasetError(f"{name} coordinate must be one-dimensional with at least two points")
    if not np.all(np.isfinite(values)):
        raise RainfallDatasetError(f"{name} coordinate contains non-finite values")
    differences = np.diff(values.astype(np.float64))
    if np.any(differences <= 0):
        raise RainfallDatasetError(f"{name} coordinate must be strictly increasing without duplicates")
    step = float(np.median(differences))
    if not np.allclose(differences, step, rtol=0, atol=1e-8):
        raise RainfallDatasetError(f"{name} coordinate is not regularly spaced")
    if name == "latitude" and (values.min() < -90 or values.max() > 90):
        raise RainfallDatasetError("latitude coordinate is outside [-90, 90]")
    if name == "longitude" and (values.min() < -360 or values.max() > 360):
        raise RainfallDatasetError("longitude coordinate is outside [-360, 360]")
    return step


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if all(hasattr(value, part) for part in ("year", "month", "day")):
        return date(int(value.year), int(value.month), int(value.day))
    raise RainfallDatasetError(f"Could not decode a daily date from {value!r}")


def _calendar_semantics(value: str) -> str:
    normalized = value.strip().lower()
    return {"standard": "gregorian", "gregorian": "gregorian"}.get(normalized, normalized)


def _calendar_gaps(days: Sequence[date]) -> tuple[date, ...]:
    gaps: list[date] = []
    known = set(days)
    cursor = days[0]
    while cursor < days[-1]:
        cursor += timedelta(days=1)
        if cursor not in known:
            gaps.append(cursor)
    return tuple(gaps)


class IMDRainfallDataset:
    """In-memory validated annual/multi-annual rainfall grid collection."""

    def __init__(
        self,
        dates: Sequence[date],
        values_mm: np.ma.MaskedArray,
        latitude: np.ndarray,
        longitude: np.ndarray,
        metadata: RainfallMetadata,
    ) -> None:
        self.dates = tuple(dates)
        self.values_mm = np.ma.asarray(values_mm, dtype=np.float32)
        self.latitude = np.asarray(latitude, dtype=np.float64)
        self.longitude = np.asarray(longitude, dtype=np.float64)
        self.metadata = metadata
        self._date_indices = {day: index for index, day in enumerate(self.dates)}

    @classmethod
    def open(
        cls,
        paths: str | Path | Sequence[str | Path],
        *,
        contract: GridContract | None = IMD_RAINFALL_025_CONTRACT,
        source_name: str = "IMD daily gridded rainfall 0.25 degree",
    ) -> "IMDRainfallDataset":
        """Load one or more files, validating each and their cross-file consistency.

        Pass ``contract=None`` only for isolated noncanonical fixtures or an
        explicitly reviewed compatible product. The default enforces the
        acquired IMD grid shape, extent, variable names and 0.25-degree step.
        """
        if isinstance(paths, (str, Path)):
            path_list = [Path(paths)]
        else:
            path_list = [Path(path) for path in paths]
        if not path_list:
            raise RainfallDatasetError("At least one NetCDF path is required")
        if len({path.resolve() for path in path_list}) != len(path_list):
            raise RainfallDatasetError("The same source file was supplied more than once")

        file_records: list[
            tuple[list[date], np.ma.MaskedArray, np.ndarray, np.ndarray, str, str, str, str, SourceFileMetadata]
        ] = []
        for path in path_list:
            record = cls._read_one(path, contract)
            file_records.append(record)

        base_lats = file_records[0][2]
        base_lons = file_records[0][3]
        base_units = file_records[0][4]
        base_var = file_records[0][5]
        base_calendar = file_records[0][7]
        combined: list[tuple[date, np.ma.MaskedArray]] = []
        for file_dates, file_values, lats, lons, units, variable, _, calendar, _ in file_records:
            if variable != base_var:
                raise RainfallDatasetError(f"Inconsistent rainfall variable: {variable!r} vs {base_var!r}")
            if units != base_units:
                raise RainfallDatasetError(f"Inconsistent rainfall units: {units!r} vs {base_units!r}")
            if _calendar_semantics(calendar) != _calendar_semantics(base_calendar):
                raise RainfallDatasetError(f"Inconsistent time calendars: {calendar!r} vs {base_calendar!r}")
            if lats.shape != base_lats.shape or not np.allclose(lats, base_lats, rtol=0, atol=1e-8):
                raise RainfallDatasetError("Inconsistent latitude coordinates across files")
            if lons.shape != base_lons.shape or not np.allclose(lons, base_lons, rtol=0, atol=1e-8):
                raise RainfallDatasetError("Inconsistent longitude coordinates across files")
            combined.extend((day, file_values[index]) for index, day in enumerate(file_dates))

        combined.sort(key=lambda item: item[0])
        all_dates = [item[0] for item in combined]
        duplicates = sorted({day for index, day in enumerate(all_dates[1:], start=1) if day == all_dates[index - 1]})
        if duplicates:
            raise RainfallDatasetError(f"Overlapping/duplicate dates across files: {duplicates[:5]}")
        all_values = np.ma.stack([item[1] for item in combined], axis=0).astype(np.float32)
        missing_years = tuple(year for year in range(all_dates[0].year, all_dates[-1].year + 1) if year not in {d.year for d in all_dates})
        source_files = tuple(record[8] for record in file_records)
        time_units = file_records[0][6]
        calendar = file_records[0][7]
        metadata = RainfallMetadata(
            source=source_name,
            variable=base_var,
            units=base_units,
            dates=tuple(all_dates),
            latitude=tuple(float(value) for value in base_lats),
            longitude=tuple(float(value) for value in base_lons),
            latitude_step_degrees=_validate_axis(base_lats, "latitude"),
            longitude_step_degrees=_validate_axis(base_lons, "longitude"),
            time_units=time_units,
            calendar=calendar,
            source_files=source_files,
            missing_dates=_calendar_gaps(all_dates),
            missing_years=missing_years,
        )
        return cls(all_dates, all_values, base_lats, base_lons, metadata)

    @classmethod
    def _read_one(
        cls, path: Path, contract: GridContract | None
    ) -> tuple[list[date], np.ma.MaskedArray, np.ndarray, np.ndarray, str, str, str, str, SourceFileMetadata]:
        if not path.is_file():
            raise RainfallDatasetError(f"NetCDF file does not exist: {path}")
        try:
            with netCDF4.Dataset(path, mode="r") as dataset:
                dims = dataset.dimensions
                names = contract or IMD_RAINFALL_025_CONTRACT
                required_dims = (names.time_dimension, names.latitude_dimension, names.longitude_dimension)
                for name in required_dims:
                    if name not in dims:
                        raise RainfallDatasetError(f"Missing expected dimension {name!r} in {path.name}")
                required_vars = (names.time_variable, names.latitude_variable, names.longitude_variable, names.rainfall_variable)
                for name in required_vars:
                    if name not in dataset.variables:
                        raise RainfallDatasetError(f"Missing expected variable {name!r} in {path.name}")

                lat_var = dataset.variables[names.latitude_variable]
                lon_var = dataset.variables[names.longitude_variable]
                time_var = dataset.variables[names.time_variable]
                rain_var = dataset.variables[names.rainfall_variable]
                if lat_var.dimensions != (names.latitude_dimension,):
                    raise RainfallDatasetError("Latitude variable does not match its expected dimension")
                if lon_var.dimensions != (names.longitude_dimension,):
                    raise RainfallDatasetError("Longitude variable does not match its expected dimension")
                if time_var.dimensions != (names.time_dimension,):
                    raise RainfallDatasetError("Time variable does not match its expected dimension")
                if rain_var.dimensions != (names.time_dimension, names.latitude_dimension, names.longitude_dimension):
                    raise RainfallDatasetError("Rainfall variable must use (TIME, LATITUDE, LONGITUDE) dimensions")

                lats = np.asarray(lat_var[:], dtype=np.float64)
                lons = np.asarray(lon_var[:], dtype=np.float64)
                if str(getattr(lat_var, "units", "")).strip().lower() != "degrees_north":
                    raise RainfallDatasetError("Latitude coordinate units must be degrees_north")
                if str(getattr(lon_var, "units", "")).strip().lower() != "degrees_east":
                    raise RainfallDatasetError("Longitude coordinate units must be degrees_east")
                lat_step = _validate_axis(lats, "latitude")
                lon_step = _validate_axis(lons, "longitude")
                if contract is not None:
                    checks = (
                        (len(lats) == contract.latitude_count, "latitude dimension size"),
                        (len(lons) == contract.longitude_count, "longitude dimension size"),
                        (math.isclose(lat_step, contract.grid_step_degrees, abs_tol=1e-8), "latitude resolution"),
                        (math.isclose(lon_step, contract.grid_step_degrees, abs_tol=1e-8), "longitude resolution"),
                        (math.isclose(float(lats[0]), contract.latitude_first, abs_tol=1e-8), "first latitude"),
                        (math.isclose(float(lats[-1]), contract.latitude_last, abs_tol=1e-8), "last latitude"),
                        (math.isclose(float(lons[0]), contract.longitude_first, abs_tol=1e-8), "first longitude"),
                        (math.isclose(float(lons[-1]), contract.longitude_last, abs_tol=1e-8), "last longitude"),
                    )
                    for valid, label in checks:
                        if not valid:
                            raise RainfallDatasetError(f"Unexpected IMD grid {label} in {path.name}")

                units = str(getattr(rain_var, "units", "")).strip()
                if units.lower() != names.units.lower():
                    raise RainfallDatasetError(f"Rainfall units must be {names.units!r}; got {units!r}")
                time_units = str(getattr(time_var, "units", "")).strip()
                if not time_units:
                    raise RainfallDatasetError("Time variable is missing CF time units")
                calendar = str(getattr(time_var, "calendar", "standard"))
                if calendar.lower() not in {"standard", "gregorian", "proleptic_gregorian"}:
                    raise RainfallDatasetError(f"Unsupported daily calendar {calendar!r}")
                if contract is not None:
                    if time_units != contract.time_units:
                        raise RainfallDatasetError(
                            f"Unexpected time encoding: {time_units!r}; expected {contract.time_units!r}"
                        )
                    # CF's "standard" calendar is the mixed Julian/Gregorian
                    # calendar and, for modern dates, has Gregorian day semantics.
                    if _calendar_semantics(calendar) != _calendar_semantics(contract.calendar):
                        raise RainfallDatasetError(
                            f"Unexpected calendar {calendar!r}; expected {contract.calendar!r}"
                        )
                raw_dates = netCDF4.num2date(
                    np.asarray(time_var[:]),
                    units=time_units,
                    calendar=calendar,
                    only_use_cftime_datetimes=False,
                    only_use_python_datetimes=False,
                )
                if any(
                    any(int(getattr(value, part, 0)) != 0 for part in ("hour", "minute", "second"))
                    for value in raw_dates
                ):
                    raise RainfallDatasetError("Time coordinate must represent daily values at midnight")
                days = [_as_date(value) for value in raw_dates]
                if not days:
                    raise RainfallDatasetError(f"No time values in {path.name}")
                if any(a >= b for a, b in zip(days, days[1:])):
                    raise RainfallDatasetError(f"Dates must be strictly increasing and unique in {path.name}")

                # Read unmasked raw values and apply both declared missing markers explicitly.
                rain_var.set_auto_maskandscale(False)
                raw = np.asarray(rain_var[:], dtype=np.float32)
                if raw.shape != (len(days), len(lats), len(lons)):
                    raise RainfallDatasetError(f"Rainfall shape does not match coordinates/time in {path.name}")
                mask = ~np.isfinite(raw)
                fill_values: list[float] = []
                for attr in ("_FillValue", "missing_value"):
                    if hasattr(rain_var, attr):
                        fill_values.extend(np.asarray(getattr(rain_var, attr)).astype(float).ravel().tolist())
                fill_values = sorted(set(fill_values))
                if contract is not None and fill_values != [contract.missing_value]:
                    raise RainfallDatasetError(
                        f"Unexpected missing-value markers {fill_values!r}; expected {contract.missing_value!r}"
                    )
                for missing in fill_values:
                    mask |= raw == missing
                valid_values = raw[~mask]
                if valid_values.size and np.any(valid_values < 0):
                    raise RainfallDatasetError("Rainfall contains negative values outside declared missing markers")
                values = np.ma.array(raw, mask=mask, copy=False)

                global_attrs = {key: getattr(dataset, key) for key in dataset.ncattrs()}
                variable_attrs = {key: getattr(rain_var, key) for key in rain_var.ncattrs()}
                source_metadata = SourceFileMetadata(
                    path=str(path.resolve()),
                    sha256=_sha256_file(path),
                    file_format=str(dataset.file_format),
                    time_units=time_units,
                    calendar=calendar,
                    dimensions={name: len(dimension) for name, dimension in dims.items()},
                    missing_markers=tuple(fill_values),
                    masked_value_count=int(np.count_nonzero(mask)),
                    variable_attributes=variable_attrs,
                    global_attributes=global_attrs,
                    source_history=str(global_attrs.get("history", "")) or None,
                )
                return days, values, lats, lons, units, names.rainfall_variable, time_units, calendar, source_metadata
        except RainfallDatasetError:
            raise
        except Exception as exc:
            raise RainfallDatasetError(f"Could not read/validate NetCDF file {path}: {exc}") from exc

    def daily_rainfall(self, day: date | str) -> RainfallDailyGrid:
        normalized = _parse_requested_date(day)
        index = self._date_indices.get(normalized)
        if index is None:
            raise RainfallDateUnavailableError(normalized.isoformat())
        return RainfallDailyGrid(
            day=normalized,
            values_mm=self.values_mm[index].copy(),
            units=self.metadata.units,
            source=self.metadata.source,
            dataset_date_start=self.metadata.date_start,
            dataset_date_end=self.metadata.date_end,
        )

    def query_grid_cell(
        self,
        latitude: float,
        longitude: float,
        day: date | str,
        *,
        method: Literal["auto", "exact", "nearest"] = "auto",
    ) -> GridCellObservation:
        lat = _validate_query_coordinate(latitude, "latitude", -90, 90)
        lon = _validate_query_coordinate(longitude, "longitude", -180, 360)
        normalized_day = _parse_requested_date(day)
        if normalized_day not in self._date_indices:
            raise RainfallDateUnavailableError(normalized_day.isoformat())
        lats = self.latitude
        lons = self.longitude
        if lat < lats[0] - 1e-8 or lat > lats[-1] + 1e-8 or lon < lons[0] - 1e-8 or lon > lons[-1] + 1e-8:
            raise RainfallCoordinateError("Requested coordinate is outside the dataset grid extent")
        row = int(np.argmin(np.abs(lats - lat)))
        col = int(np.argmin(np.abs(lons - lon)))
        exact = math.isclose(float(lats[row]), lat, abs_tol=1e-8) and math.isclose(float(lons[col]), lon, abs_tol=1e-8)
        if method == "exact" and not exact:
            raise RainfallCoordinateError("Requested coordinate is not an exact grid point")
        if method not in ("auto", "exact", "nearest"):
            raise RainfallCoordinateError(f"Unsupported lookup method: {method!r}")
        selected_method: Literal["exact", "nearest"] = "exact" if exact else "nearest"
        observation = self.values_mm[self._date_indices[normalized_day], row, col]
        is_missing = bool(np.ma.is_masked(observation))
        value = None if is_missing else float(observation)
        grid_lat, grid_lon = float(lats[row]), float(lons[col])
        return GridCellObservation(
            requested_latitude=lat,
            requested_longitude=lon,
            grid_latitude=grid_lat,
            grid_longitude=grid_lon,
            lookup_method=selected_method,
            distance_km=_haversine_km(lat, lon, grid_lat, grid_lon),
            day=normalized_day,
            rainfall_mm=value,
            is_missing=is_missing,
            units=self.metadata.units,
            source=self.metadata.source,
            dataset_date_start=self.metadata.date_start,
            dataset_date_end=self.metadata.date_end,
        )

    def monthly_rainfall(
        self, year: int, month: int, *, statistic: Literal["total", "mean_daily"] = "total", allow_incomplete: bool = False
    ) -> RainfallAggregation:
        if month < 1 or month > 12:
            raise ValueError("month must be between 1 and 12")
        start = date(year, month, 1)
        end = date(year + (month == 12), 1 if month == 12 else month + 1, 1) - timedelta(days=1)
        return self._aggregate(start, end, statistic=statistic, allow_incomplete=allow_incomplete)

    def annual_rainfall(
        self, year: int, *, allow_incomplete: bool = False
    ) -> RainfallAggregation:
        start = date(year, 1, 1)
        end = date(year, 12, 31)
        return self._aggregate(start, end, statistic="total", allow_incomplete=allow_incomplete)

    def monsoon_rainfall(
        self, year: int, *, allow_incomplete: bool = False
    ) -> RainfallAggregation:
        return self._aggregate(date(year, 6, 1), date(year, 9, 30), statistic="total", allow_incomplete=allow_incomplete)

    def completeness_report(self, start: date, end: date) -> RainfallAggregation:
        return self._aggregate(start, end, statistic="total", allow_incomplete=True)

    def _aggregate(
        self,
        start: date,
        end: date,
        *,
        statistic: Literal["total", "mean_daily"],
        allow_incomplete: bool,
    ) -> RainfallAggregation:
        if end < start:
            raise ValueError("period end must be on or after start")
        expected = (end - start).days + 1
        expected_dates = tuple(start + timedelta(days=offset) for offset in range(expected))
        indices = [self._date_indices[day] for day in expected_dates if day in self._date_indices]
        present_dates = {self.dates[index] for index in indices}
        missing_dates = tuple(day for day in expected_dates if day not in present_dates)
        if not indices:
            empty = np.ma.masked_all(self.values_mm.shape[1:], dtype=np.float32)
            result_units = "mm/day" if statistic == "mean_daily" else self.metadata.units
            return RainfallAggregation(start, end, statistic, result_units, empty,
                                       np.zeros(empty.shape, dtype=np.uint16), expected, 0,
                                       missing_dates, False)
        selected = self.values_mm[indices]
        valid_counts = np.sum(~np.ma.getmaskarray(selected), axis=0, dtype=np.uint16)
        sums = np.ma.sum(selected, axis=0, dtype=np.float64)
        date_complete = not missing_dates
        cells_complete = (valid_counts == expected) & date_complete
        values = np.ma.array(sums, mask=~cells_complete, dtype=np.float32)
        if statistic == "mean_daily":
            denominator = valid_counts.astype(np.float64) if allow_incomplete else np.full(valid_counts.shape, expected)
            mean_mask = (denominator == 0) | ((not allow_incomplete) & ~cells_complete)
            values = np.ma.array(np.asarray(sums) / np.maximum(denominator, 1), mask=mean_mask, dtype=np.float32)
        elif allow_incomplete:
            values = np.ma.array(sums, mask=(valid_counts == 0), dtype=np.float32)
        period_complete = date_complete
        return RainfallAggregation(
            period_start=start,
            period_end=end,
            statistic=statistic,
            units="mm/day" if statistic == "mean_daily" else self.metadata.units,
            values_mm=values,
            valid_day_count=valid_counts,
            expected_day_count=expected,
            dates_present=len(indices),
            missing_dates=missing_dates,
            period_is_complete=period_complete,
        )


def _parse_requested_date(value: date | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("date must be an ISO YYYY-MM-DD date") from exc
    raise ValueError("date must be a date or ISO YYYY-MM-DD string")


def _validate_query_coordinate(value: float, name: str, minimum: float, maximum: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise RainfallCoordinateError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise RainfallCoordinateError(f"{name} must be finite and in [{minimum}, {maximum}]")
    return result


def _haversine_km(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    radius_km = 6371.0088
    phi_a, phi_b = math.radians(lat_a), math.radians(lat_b)
    d_phi = math.radians(lat_b - lat_a)
    d_lam = math.radians(lon_b - lon_a)
    h = math.sin(d_phi / 2) ** 2 + math.cos(phi_a) * math.cos(phi_b) * math.sin(d_lam / 2) ** 2
    return radius_km * 2 * math.asin(min(1.0, math.sqrt(h)))
