"""NOAA OISST v2.1 daily sea surface temperature anomaly service.

Downloads real daily NetCDF grids from NOAA NCEI (with ERDDAP fallback),
caches NetCDF and equirectangular RGBA PNG renders on disk, normalizes 0..360
and -180..180 longitudes, keeps land/missing cells transparent, and serves
exact 0.25-degree nearest-grid-cell ocean anomaly lookups.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import xarray as xr
from PIL import Image

NCEI_BASE = "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr"
ERDDAP_FINAL = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.nc"
ERDDAP_PRELIM = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21NrtAgg.nc"

MIN_SUPPORTED_DATE = date(1981, 9, 1)

# Key historical ENSO / climate reference dates present in NOAA OISST v2.1
FEATURED_DATES = [
    {"date": "1997-11-15", "label": "Nov 1997 · Super El Niño", "phase": "El Niño"},
    {"date": "1999-12-15", "label": "Dec 1999 · Strong La Niña", "phase": "La Niña"},
    {"date": "2009-11-15", "label": "Nov 2009 · El Niño + Indian Deficit", "phase": "El Niño"},
    {"date": "2010-11-15", "label": "Nov 2010 · Strong La Niña", "phase": "La Niña"},
    {"date": "2015-11-15", "label": "Nov 2015 · Super El Niño", "phase": "El Niño"},
    {"date": "2020-11-15", "label": "Nov 2020 · La Niña Triple-Dip", "phase": "La Niña"},
    {"date": "2023-11-15", "label": "Nov 2023 · El Niño", "phase": "El Niño"},
]

# Symmetric diverging color ramp around 0.0 °C (-4.0 to +4.0 °C).
COLOR_STOPS_C = np.array([-4.0, -2.5, -1.0, -0.25, 0.0, 0.25, 1.0, 2.5, 4.0], dtype=np.float32)
COLOR_STOPS_RGB = np.array(
    [
        [16, 46, 138],    # -4.0 deep cobalt
        [31, 108, 209],   # -2.5 ocean blue
        [92, 182, 232],   # -1.0 cerulean
        [205, 228, 240],  # -0.25 cool mist
        [238, 241, 244],  #  0.0 neutral pearl
        [248, 224, 194],  # +0.25 warm sand
        [242, 154, 62],   # +1.0 amber orange
        [214, 58, 34],    # +2.5 vermilion
        [125, 11, 20],    # +4.0 deep crimson
    ],
    dtype=np.float32,
)
COLOR_STOP_ALPHA = np.array([235, 228, 215, 175, 138, 175, 215, 230, 240], dtype=np.float32)

_NC_FILE_RE = re.compile(r"oisst-avhrr-v02r01\.(\d{8})(_preliminary)?\.nc")
logger = logging.getLogger("vcc.data.oisst")


class UpstreamUnavailableError(RuntimeError):
    """Raised when NOAA data servers cannot be reached or return an error."""


class DateNotAvailableError(ValueError):
    """Raised when a requested date is invalid or absent in NOAA OISST v2.1."""


class InvalidOISSTRequestError(DateNotAvailableError):
    """Raised when date syntax or requested historical bounds are invalid."""


class OISSTService:
    """Manages retrieval, caching, rendering, and point inspection of NOAA OISST v2.1."""

    def __init__(self, cache_dir: Path, timeout_seconds: float = 45.0) -> None:
        self.cache_dir = Path(cache_dir)
        self.nc_dir = self.cache_dir / "nc"
        self.png_dir = self.cache_dir / "png"
        self.meta_dir = self.cache_dir / "meta"
        for d in (self.nc_dir, self.png_dir, self.meta_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout_seconds
        self._lock_guard = threading.Lock()
        self._date_locks: dict[str, threading.Lock] = {}
        self._catalog_lock = threading.Lock()
        self._catalog_cache: dict[str, Any] | None = None
        self._catalog_expires_at = 0.0
        self._grid_lock = threading.Lock()
        self._grid_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = {}

    def _lock_for(self, date_str: str) -> threading.Lock:
        with self._lock_guard:
            lock = self._date_locks.get(date_str)
            if lock is None:
                lock = threading.Lock()
                self._date_locks[date_str] = lock
            return lock

    @staticmethod
    def validate_date_str(date_str: str) -> date:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_str.strip()):
            logger.warning("Invalid OISST date request", extra={"event": "data_validation_failure", "dataset": "NOAA OISST v2.1", "date": date_str})
            raise InvalidOISSTRequestError(f"Invalid date format '{date_str}'; expected YYYY-MM-DD.")
        try:
            parsed = datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
        except ValueError as exc:
            logger.warning("Invalid OISST calendar date", extra={"event": "data_validation_failure", "dataset": "NOAA OISST v2.1", "date": date_str, "error": str(exc)})
            raise InvalidOISSTRequestError(f"Invalid date format '{date_str}'; expected YYYY-MM-DD.") from exc
        if parsed < MIN_SUPPORTED_DATE:
            logger.warning("OISST date predates dataset", extra={"event": "data_validation_failure", "dataset": "NOAA OISST v2.1", "date": date_str})
            raise InvalidOISSTRequestError(
                f"Date {date_str} predates NOAA OISST v2.1 start ({MIN_SUPPORTED_DATE.isoformat()})."
            )
        return parsed

    @staticmethod
    def _atomic_write_bytes(path: Path, data: bytes) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def _nc_path(self, date_str: str) -> Path:
        return self.nc_dir / f"oisst-v2.1.{date_str}.nc"

    def _meta_path(self, date_str: str) -> Path:
        return self.meta_dir / f"{date_str}.json"

    def _png_path(self, date_str: str) -> Path:
        return self.png_dir / f"oisst-anom.{date_str}.png"

    def _download_from_ncei(self, d: date) -> tuple[bytes, dict[str, str]] | None:
        yyyymm = d.strftime("%Y%m")
        yyyymmdd = d.strftime("%Y%m%d")
        candidates = [
            (f"{NCEI_BASE}/{yyyymm}/oisst-avhrr-v02r01.{yyyymmdd}.nc", "final"),
            (f"{NCEI_BASE}/{yyyymm}/oisst-avhrr-v02r01.{yyyymmdd}_preliminary.nc", "preliminary"),
        ]
        saw_network_error = False
        last_exc: Exception | None = None
        with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
            for url, status in candidates:
                try:
                    resp = client.get(url)
                except httpx.HTTPError as exc:
                    saw_network_error = True
                    last_exc = exc
                    continue
                if resp.status_code == 200 and len(resp.content) > 100_000:
                    return resp.content, {"status": status, "source_url": url, "provider": "NOAA NCEI Direct NetCDF"}
                if resp.status_code >= 500:
                    saw_network_error = True
        if saw_network_error and last_exc is not None:
            raise UpstreamUnavailableError(f"Failed contacting NOAA NCEI: {last_exc}") from last_exc
        return None

    def _download_from_erddap(self, d: date) -> tuple[bytes, dict[str, str]] | None:
        iso_noon = f"{d.isoformat()}T12:00:00Z"
        query = f"?anom[({iso_noon}):1:({iso_noon})][(0.0):1:(0.0)][(-89.875):1:(89.875)][(-179.875):1:(179.875)]"
        query_nrt = f"?anom[({iso_noon}):1:({iso_noon})][(0.0):1:(0.0)][(-89.875):1:(89.875)][(0.125):1:(359.875)]"
        attempts = [
            (ERDDAP_FINAL + query, "final"),
            (ERDDAP_PRELIM + query_nrt, "preliminary"),
        ]
        last_exc: Exception | None = None
        with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
            for url, status in attempts:
                try:
                    resp = client.get(url)
                except httpx.HTTPError as exc:
                    last_exc = exc
                    continue
                if resp.status_code == 200 and len(resp.content) > 100_000:
                    return resp.content, {"status": status, "source_url": url, "provider": "NOAA CoastWatch ERDDAP"}
        if last_exc is not None:
            raise UpstreamUnavailableError(f"Failed contacting NOAA ERDDAP: {last_exc}") from last_exc
        return None

    def ensure_netcdf(self, date_str: str) -> tuple[Path, dict[str, Any]]:
        """Ensure daily NOAA OISST v2.1 NetCDF exists on disk and return path + provenance."""
        d = self.validate_date_str(date_str)
        canon = d.isoformat()
        nc_path = self._nc_path(canon)
        meta_path = self._meta_path(canon)

        with self._lock_for(canon):
            if nc_path.exists() and nc_path.stat().st_size > 100_000:
                try:
                    self.validate_netcdf(nc_path)
                    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
                    # Re-verify cached preliminary files once they are > 15 days old in case final replaced them.
                    if not (meta.get("status") == "preliminary" and (date.today() - d).days > 15):
                        logger.info("OISST cache hit", extra={"event": "cache_hit", "dataset": "NOAA OISST v2.1", "date": canon, "cache": "netcdf"})
                        return nc_path, meta
                except Exception as exc:
                    logger.warning("Rejecting invalid OISST cache file", extra={"event": "data_validation_failure", "dataset": "NOAA OISST v2.1", "date": canon, "cache": "netcdf", "error": str(exc)})
                    nc_path.unlink(missing_ok=True)
                    meta_path.unlink(missing_ok=True)
                    self._png_path(canon).unlink(missing_ok=True)

            logger.info("OISST cache miss; retrieving upstream", extra={"event": "cache_miss", "dataset": "NOAA OISST v2.1", "date": canon, "cache": "netcdf"})

            ncei_err: UpstreamUnavailableError | None = None
            try:
                result = self._download_from_ncei(d)
            except UpstreamUnavailableError as exc:
                logger.warning("NOAA NCEI retrieval failed", extra={"event": "upstream_error", "dataset": "NOAA OISST v2.1", "date": canon, "error": str(exc)})
                ncei_err = exc
                result = None
            if result is None:
                try:
                    result = self._download_from_erddap(d)
                except UpstreamUnavailableError:
                    logger.warning("NOAA ERDDAP retrieval failed", extra={"event": "upstream_error", "dataset": "NOAA OISST v2.1", "date": canon})
                    if ncei_err is not None:
                        raise ncei_err
                    raise
            if result is None:
                if ncei_err is not None:
                    raise ncei_err
                raise DateNotAvailableError(f"No NOAA OISST v2.1 observation published yet for {canon}.")

            payload, provenance = result
            temp_path = nc_path.with_suffix(".validate.tmp.nc")
            try:
                temp_path.write_bytes(payload)
                self.validate_netcdf(temp_path)
            except Exception as exc:
                temp_path.unlink(missing_ok=True)
                logger.exception("NOAA returned an invalid NetCDF", extra={"event": "data_validation_failure", "dataset": "NOAA OISST v2.1", "date": canon})
                raise UpstreamUnavailableError(f"NOAA OISST file failed validation for {canon}: {exc}") from exc
            os.replace(temp_path, nc_path)
            logger.info("OISST data retrieved and validated", extra={"event": "upstream_retrieval", "dataset": "NOAA OISST v2.1", "date": canon})
            provenance["date"] = canon
            provenance["cached_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
            self._atomic_write_bytes(meta_path, json.dumps(provenance, indent=2).encode("utf-8"))
            # Invalidate stale PNG if file just updated from preliminary to final.
            png_path = self._png_path(canon)
            if png_path.exists():
                png_path.unlink(missing_ok=True)
            return nc_path, provenance

    @staticmethod
    def validate_netcdf(nc_path: Path) -> None:
        """Reject malformed files and fields that are not daily 0.25-degree SST anomalies."""
        with xr.open_dataset(nc_path, mask_and_scale=True) as ds:
            if "anom" not in ds.data_vars or "lat" not in ds.coords or "lon" not in ds.coords:
                raise ValueError("Required anom variable and lat/lon coordinates are missing")
            field = ds["anom"].squeeze(drop=True)
            if field.ndim != 2 or set(field.dims) != {"lat", "lon"}:
                raise ValueError(f"Expected one 2D lat/lon anomaly field; got dimensions {field.dims}")
            lats = np.asarray(ds["lat"].values, dtype=np.float64)
            lons = np.asarray(ds["lon"].values, dtype=np.float64)
            if field.sizes.get("lat") != lats.size or field.sizes.get("lon") != lons.size:
                raise ValueError("Anomaly field dimensions do not match coordinate lengths")
            if lats.size < 2 or lons.size < 2 or not np.all(np.isfinite(lats)) or not np.all(np.isfinite(lons)):
                raise ValueError("Latitude/longitude coordinates are empty or non-finite")
            if (lats.size, lons.size) != (720, 1440):
                raise ValueError(f"Expected global OISST dimensions 720x1440; got {lats.size}x{lons.size}")
            lat_step = np.abs(np.diff(lats))
            lon_step = np.abs(np.diff(lons))
            if not (np.allclose(lat_step, 0.25, atol=0.002) and np.allclose(lon_step, 0.25, atol=0.002)):
                raise ValueError("Unexpected OISST grid spacing; expected 0.25 degrees")
            if np.min(lats) < -90 or np.max(lats) > 90 or np.min(lons) < -180.5 or np.max(lons) > 360:
                raise ValueError("Coordinates fall outside geographic bounds")
            units = str(ds["anom"].attrs.get("units", "")).strip().lower().replace(" ", "")
            if units not in {"celsius", "degree_c", "degrees_c", "degc", "°c", "degree_celsius", "degrees_celsius"}:
                raise ValueError(f"Unexpected anomaly units {ds['anom'].attrs.get('units')!r}; expected Celsius")

    def _get_normalized_grid(
        self, date_str: str, nc_path: Path
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Return cached (arr, lats, lons_sorted, attrs), guarding libhdf5 against concurrent opens."""
        with self._grid_lock:
            cached = self._grid_cache.get(date_str)
            if cached is not None:
                return cached
            loaded = self._load_normalized_grid(nc_path)
            if len(self._grid_cache) >= 4:
                oldest = next(iter(self._grid_cache))
                self._grid_cache.pop(oldest, None)
            self._grid_cache[date_str] = loaded
            return loaded

    @staticmethod
    def _load_normalized_grid(nc_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Load 2D `anom` field ordered North-to-South (`+90..-90`) and `-180..+180` West-to-East."""
        with xr.open_dataset(nc_path, mask_and_scale=True) as ds:
            da = ds["anom"].squeeze(drop=True)
            # Load raw numpy values into memory before closing dataset.
            arr = np.asarray(da.values, dtype=np.float32)
            lats = np.asarray(ds["lat"].values, dtype=np.float64)
            lons = np.asarray(ds["lon"].values, dtype=np.float64)

            title = str(ds.attrs.get("title", ""))
            inferred_status = "preliminary" if "preliminary" in title.lower() else "final"
            anom_attrs = dict(ds["anom"].attrs)
            global_attrs = {
                "title": title,
                "baseline_text": "1971-2000",
                "inferred_status": inferred_status,
                "units": str(anom_attrs.get("units", "Celsius")),
                "long_name": str(anom_attrs.get("long_name", "Daily sea surface temperature anomalies")),
                "time_coverage_start": str(ds.attrs.get("time_coverage_start", "")),
                "metadata_link": str(ds.attrs.get("metadata_link", "")),
            }

        # Normalize longitudes to (-180, +180) ascending so image x=0 is -180W and x=end is +180E.
        lons_pm180 = ((lons + 180.0) % 360.0) - 180.0
        lon_order = np.argsort(lons_pm180, kind="mergesort")
        lons_sorted = lons_pm180[lon_order]
        arr = arr[:, lon_order]

        # Normalize latitudes descending (+89.875 -> -89.875) so image row y=0 is +90N top pole.
        if lats[0] < lats[-1]:
            lat_order = np.arange(len(lats) - 1, -1, -1)
            lats = lats[lat_order]
            arr = arr[lat_order, :]

        return arr, lats, lons_sorted, global_attrs

    @classmethod
    def render_anom_rgba(cls, arr: np.ndarray) -> bytes:
        """Convert 2D float32 °C anomaly array (N->S, -180->180) into transparent equirectangular PNG bytes."""
        finite = np.isfinite(arr)
        rgba = np.zeros((*arr.shape, 4), dtype=np.uint8)
        if not np.any(finite):
            buf = BytesIO()
            Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
            return buf.getvalue()

        vals = np.clip(arr[finite], COLOR_STOPS_C[0], COLOR_STOPS_C[-1])
        r = np.interp(vals, COLOR_STOPS_C, COLOR_STOPS_RGB[:, 0])
        g = np.interp(vals, COLOR_STOPS_C, COLOR_STOPS_RGB[:, 1])
        b = np.interp(vals, COLOR_STOPS_C, COLOR_STOPS_RGB[:, 2])
        a = np.interp(vals, COLOR_STOPS_C, COLOR_STOP_ALPHA)

        rgba[finite, 0] = np.round(r).astype(np.uint8)
        rgba[finite, 1] = np.round(g).astype(np.uint8)
        rgba[finite, 2] = np.round(b).astype(np.uint8)
        rgba[finite, 3] = np.round(a).astype(np.uint8)

        buf = BytesIO()
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", compress_level=6)
        return buf.getvalue()

    def get_layer_png(self, date_str: str) -> tuple[bytes, dict[str, Any]]:
        """Return equirectangular transparent PNG bytes and provenance for `date_str`."""
        nc_path, provenance = self.ensure_netcdf(date_str)
        canon = provenance.get("date", date_str)
        png_path = self._png_path(canon)

        with self._lock_for(f"png:{canon}"):
            if png_path.exists() and png_path.stat().st_size > 1000:
                try:
                    with Image.open(png_path) as cached_png:
                        if cached_png.format != "PNG" or cached_png.size != (1440, 720):
                            raise ValueError("Cached OISST raster must be a 1440x720 PNG")
                        cached_png.verify()
                    return png_path.read_bytes(), provenance
                except Exception as exc:
                    logger.warning("Rejecting invalid OISST raster cache", extra={"event": "data_validation_failure", "dataset": "NOAA OISST v2.1", "date": canon, "cache": "png", "error": str(exc)})
                    png_path.unlink(missing_ok=True)
            arr, lats, lons_sorted, attrs = self._get_normalized_grid(canon, nc_path)
            if "status" not in provenance:
                provenance["status"] = attrs["inferred_status"]
            png_bytes = self.render_anom_rgba(arr)
            self._atomic_write_bytes(png_path, png_bytes)
            return png_bytes, provenance

    def lookup_value(self, lat: float, lon: float, date_str: str) -> dict[str, Any]:
        """Lookup nearest 0.25-degree grid cell for (`lat`, `lon`) on `date_str`."""
        if not (-90.0 <= lat <= 90.0):
            raise DateNotAvailableError(f"Latitude {lat} out of bounds [-90, 90].")
        lon_norm = ((float(lon) + 180.0) % 360.0) - 180.0

        nc_path, provenance = self.ensure_netcdf(date_str)
        canon = provenance.get("date", date_str)
        arr, lats, lons_sorted, attrs = self._get_normalized_grid(canon, nc_path)

        i_lat = int(np.argmin(np.abs(lats - lat)))
        # Circular shortest angular distance along [-180, 180).
        lon_diff = np.abs(((lons_sorted - lon_norm + 180.0) % 360.0) - 180.0)
        i_lon = int(np.argmin(lon_diff))

        cell_lat = round(float(lats[i_lat]), 3)
        cell_lon = round(float(lons_sorted[i_lon]), 3)
        raw_val = arr[i_lat, i_lon]
        status = provenance.get("status") or attrs["inferred_status"]

        is_ocean = bool(np.isfinite(raw_val))
        value_c = round(float(raw_val), 2) if is_ocean else None

        return {
            "date": canon,
            "dataset": "NOAA OISST v2.1",
            "variable": "anom",
            "data_kind": "daily_sst_anomaly",
            "absolute_sst_available": False,
            "units": "°C",
            "baseline": "1971–2000",
            "resolution_deg": 0.25,
            "status": status,
            "requested": {"lat": round(float(lat), 4), "lon": round(lon_norm, 4)},
            "grid_cell": {"lat": cell_lat, "lon": cell_lon},
            "is_ocean": is_ocean,
            "missing": not is_ocean,
            "value_c": value_c,
            "message": (
                f"Observed daily SST anomaly ({status}) relative to 1971–2000 climatology."
                if is_ocean
                else "Land or ice-masked cell — no valid ocean SST observation at nearest 0.25° cell."
            ),
        }

    def lookup_region_mean(self, date_str: str, comparison_date: str | None = None) -> dict[str, Any]:
        """Cosine-latitude weighted daily OISST anomaly over the Niño 3.4 box.

        This is an OISST diagnostic, not NOAA's three-month RONI or ONI index.
        A value is returned only when at least 90% of expected ocean grid cells
        are present; coverage counts are included for transparency.
        """
        def one(day: str) -> dict[str, Any]:
            nc_path, provenance = self.ensure_netcdf(day)
            canon = provenance.get("date", day)
            arr, lats, lons, _ = self._get_normalized_grid(canon, nc_path)
            lat_mask = (lats >= -5.0) & (lats <= 5.0)
            lon_mask = (lons >= -170.0) & (lons <= -120.0)
            region = arr[np.ix_(lat_mask, lon_mask)]
            region_lats = lats[lat_mask]
            expected = int(region.size)
            valid = np.isfinite(region)
            count = int(valid.sum())
            fraction = count / expected if expected else 0.0
            weights = np.broadcast_to(np.cos(np.deg2rad(region_lats))[:, None], region.shape)
            value = None
            if count and fraction >= 0.90:
                value = float(np.sum(region[valid] * weights[valid]) / np.sum(weights[valid]))
            return {"date": canon, "value_c": round(value, 3) if value is not None else None,
                    "valid_cell_count": count, "expected_cell_count": expected,
                    "valid_cell_fraction": round(fraction, 4),
                    "complete": fraction >= 0.90,
                    "status": provenance.get("status", "unknown")}

        selected = one(date_str)
        comparison = one(comparison_date) if comparison_date else None
        return {
            "dataset": "NOAA OISST v2.1", "variable": "anom", "data_kind": "daily_sst_anomaly",
            "units": "°C", "baseline": "1971–2000", "resolution_deg": 0.25,
            "region": {"name": "Niño 3.4", "latitude_bounds_deg": [-5, 5], "longitude_bounds_deg": [-170, -120]},
            "method": "cosine-latitude weighted mean of available 0.25° daily anomaly cells; reported only with >=90% cell coverage",
            "is_official_enso_index": False, "interpretation": "Daily OISST diagnostic; distinct from 3-month CPC RONI and ONI",
            "observation": selected, "comparison": comparison,
        }

    def list_cached_dates(self) -> list[str]:
        dates = []
        for p in self.nc_dir.glob("oisst-v2.1.????-??-??.nc"):
            dates.append(p.stem.split(".")[-1])
        return sorted(set(dates))

    def _scrape_month_directory(self, client: httpx.Client, yyyymm: str) -> tuple[list[str], list[str]]:
        url = f"{NCEI_BASE}/{yyyymm}/"
        resp = client.get(url)
        if resp.status_code != 200:
            return [], []
        final_dates: set[str] = set()
        prelim_dates: set[str] = set()
        for m in _NC_FILE_RE.finditer(resp.text):
            raw_d, prelim_flag = m.group(1), m.group(2)
            iso = f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}"
            if prelim_flag:
                prelim_dates.add(iso)
            else:
                final_dates.add(iso)
        all_sorted = sorted(final_dates | prelim_dates)
        return all_sorted, sorted(prelim_dates - final_dates)

    def get_available_dates_catalog(self) -> dict[str, Any]:
        """Discover verified NOAA OISST v2.1 coverage bounds, recent dates, and cached dates."""
        with self._catalog_lock:
            now = time.monotonic()
            if self._catalog_cache is not None and now < self._catalog_expires_at:
                # Refresh cached_dates dynamically in case new NetCDFs finished downloading.
                snapshot = dict(self._catalog_cache)
                snapshot["cached_dates"] = self.list_cached_dates()
                return snapshot

            today = date.today()
            curr_ym = today.strftime("%Y%m")
            prev_ym = (today.replace(day=1) - timedelta(days=1)).strftime("%Y%m")

            recent_dates: list[str] = []
            preliminary_dates: list[str] = []
            upstream_ok = False
            upstream_error = None

            try:
                timeout_cfg = httpx.Timeout(connect=3.0, read=5.0, write=3.0, pool=3.0)
                with httpx.Client(timeout=timeout_cfg, follow_redirects=True) as client:
                    all_d, prelim_d = self._scrape_month_directory(client, curr_ym)
                    if all_d:
                        upstream_ok = True
                        recent_dates.extend(all_d)
                        preliminary_dates.extend(prelim_d)
                    if len(recent_dates) < 15 and prev_ym != curr_ym:
                        all_p, prelim_p = self._scrape_month_directory(client, prev_ym)
                        if all_p:
                            upstream_ok = True
                            recent_dates.extend(all_p)
                            preliminary_dates.extend(prelim_p)
            except httpx.HTTPError as exc:
                upstream_error = str(exc)
                logger.warning("NOAA date catalog unavailable", extra={"event": "upstream_error", "dataset": "NOAA OISST v2.1", "error": upstream_error})

            cached = self.list_cached_dates()
            recent_dates = sorted(set(recent_dates))
            preliminary_dates = sorted(set(preliminary_dates))
            final_recent = sorted(set(recent_dates) - set(preliminary_dates))

            latest_available = recent_dates[-1] if recent_dates else (cached[-1] if cached else None)
            latest_final = final_recent[-1] if final_recent else None

            catalog = {
                "dataset": "NOAA OISST v2.1",
                "variable": "anom",
                "min_date": MIN_SUPPORTED_DATE.isoformat(),
                "max_date": latest_available,
                "latest_available_date": latest_available,
                "latest_final_date": latest_final,
                "preliminary_dates": preliminary_dates,
                "recent_dates": recent_dates[-35:],
                "featured_dates": FEATURED_DATES,
                "cached_dates": cached,
                "upstream_reachable": upstream_ok,
                "upstream_error": upstream_error,
            }
            # Cache shorter if upstream failed so recovery is immediate.
            self._catalog_cache = catalog
            self._catalog_expires_at = now + (1800.0 if upstream_ok else 30.0)
            return dict(catalog)

    def get_metadata_payload(self) -> dict[str, Any]:
        # Avoid blocking /metadata behind an uncached NCEI scrape if /dates is called in parallel.
        with self._catalog_lock:
            catalog = dict(self._catalog_cache) if self._catalog_cache is not None else None
        cached_dates = self.list_cached_dates()
        latest_available = (
            (catalog or {}).get("latest_available_date")
            or (cached_dates[-1] if cached_dates else None)
        )
        latest_final = (catalog or {}).get("latest_final_date")
        return {
            "dataset": "NOAA OISST v2.1 — Daily Optimum Interpolation Sea Surface Temperature",
            "short_name": "NOAA OISST v2.1 (AVHRR-Only)",
            "variable": "anom",
            "variable_description": "Daily sea surface temperature anomaly",
            "units": "°C",
            "climatology_baseline": "1971–2000 OI.v2 SST",
            "spatial_resolution_deg": 0.25,
            "grid_shape": {"lat": 720, "lon": 1440},
            "data_kind": "daily_sst_anomaly",
            "absolute_sst_available": False,
            "point_value_semantics": "nearest single 0.25-degree grid-cell anomaly; not a regional or ENSO index",
            "layer_semantics": "full global daily anomaly raster; transparent land and missing cells",
            "coordinate_convention": "API normalizes dataset 0..360 longitude to -180..+180 equirectangular projection; north pole at top.",
            "coverage": "Global oceans (land and unmasked missing cells remain transparent)",
            "historical_start": MIN_SUPPORTED_DATE.isoformat(),
            "latest_available_date": latest_available,
            "latest_final_date": latest_final,
            "latency_note": "Recent ~14 days are NOAA Preliminary (NRT, 1-day latency) before Final reprocessing.",
            "visual_scale_c": {
                "min": float(COLOR_STOPS_C[0]),
                "neutral": 0.0,
                "max": float(COLOR_STOPS_C[-1]),
                "valid_data_min": -12.0,
                "valid_data_max": 12.0,
                "stops": [
                    {
                        "value_c": float(v),
                        "rgb": [int(c) for c in rgb],
                        "css": f"rgb({int(rgb[0])}, {int(rgb[1])}, {int(rgb[2])})",
                    }
                    for v, rgb in zip(COLOR_STOPS_C, COLOR_STOPS_RGB)
                ],
            },
            "sources": {
                "product_page": "https://www.ncei.noaa.gov/products/optimum-interpolation-sst",
                "ncei_archive": NCEI_BASE,
                "doi": "https://doi.org/10.25921/RE9P-PT57",
            },
        }
