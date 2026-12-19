"""Copernicus ERA5 reanalysis atmospheric wind service.

Retrieves 10m wind components (u10, v10) via the official Copernicus Climate Data
Store (CDS) API when user credentials are configured (~/.cdsapirc or CDSAPI_KEY),
normalizes coordinates and CDS NetCDF/GRIB structures, computes wind speed and
meteorological wind direction (direction FROM which wind blows), caches hourly
grids on disk, and refuses to fabricate wind fields if auth/retrieval fails.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import xarray as xr

CDS_COLLECTION_URL = (
    "https://cds.climate.copernicus.eu/api/catalogue/v1/collections/"
    "reanalysis-era5-single-levels"
)
CDS_DATASET_PAGE = "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels"
CDS_MIN_DATE = date(1940, 1, 1)

COMPASS_16 = (
    "N", "NNE", "NE", "ENE",
    "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW",
    "W", "WNW", "NW", "NNW",
)

# Future-ready atmospheric level registry; Phase 3 connects 10m surface wind.
ATMOSPHERIC_LEVELS = {
    "10m": {
        "id": "10m",
        "label": "10 m Surface Wind",
        "cds_dataset": "reanalysis-era5-single-levels",
        "cds_variables": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
        "u_var": "u10",
        "v_var": "v10",
        "units": "m/s",
        "available": True,
    },
    "850hPa": {
        "id": "850hPa",
        "label": "850 hPa Lower-Troposphere Wind",
        "cds_dataset": "reanalysis-era5-pressure-levels",
        "cds_variables": ["u_component_of_wind", "v_component_of_wind"],
        "u_var": "u",
        "v_var": "v",
        "units": "m/s",
        "available": False,
    },
    "250hPa": {
        "id": "250hPa",
        "label": "250 hPa Jet-Stream Wind",
        "cds_dataset": "reanalysis-era5-pressure-levels",
        "cds_variables": ["u_component_of_wind", "v_component_of_wind"],
        "u_var": "u",
        "v_var": "v",
        "units": "m/s",
        "available": False,
    },
}

WIND_SPEED_STOPS_MS = [
    {"speed_ms": 0.0, "rgb": [46, 86, 138], "css": "rgb(46, 86, 138)"},
    {"speed_ms": 4.0, "rgb": [66, 165, 196], "css": "rgb(66, 165, 196)"},
    {"speed_ms": 8.0, "rgb": [92, 201, 185], "css": "rgb(92, 201, 185)"},
    {"speed_ms": 13.0, "rgb": [214, 163, 78], "css": "rgb(214, 163, 78)"},
    {"speed_ms": 20.0, "rgb": [224, 96, 78], "css": "rgb(224, 96, 78)"},
]

_CACHE_FILE_RE = re.compile(r"^era5_([a-zA-Z0-9]+)_(\d{4}-\d{2}-\d{2})_(\d{2})\.nc$")
logger = logging.getLogger("vcc.data.era5")


class WindAuthRequiredError(PermissionError):
    """Raised when Copernicus CDS API credentials are absent or rejected."""


class WindDateUnavailableError(ValueError):
    """Raised when requested wind date, hour, or atmospheric level is invalid."""


class WindInvalidRequestError(WindDateUnavailableError):
    """Raised for malformed date/hour inputs or dates before the dataset starts."""


class WindUpstreamError(RuntimeError):
    """Raised when Copernicus CDS retrieval or NetCDF parsing fails."""


def compute_wind_speed_and_direction(
    u: np.ndarray | float,
    v: np.ndarray | float,
    calm_threshold: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute wind speed (m/s) and meteorological FROM-direction (degrees 0..360).

    Convention:
      +u = eastward flow (wind FROM West = 270 deg)
      +v = northward flow (wind FROM South = 180 deg)
      direction_from_deg = (atan2(-u, -v) * 180/pi + 360) % 360
    Calm (< calm_threshold) or non-finite cells yield NaN for direction.
    """
    u_arr = np.asarray(u, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    valid = np.isfinite(u_arr) & np.isfinite(v_arr)

    speed = np.full(u_arr.shape, np.nan, dtype=np.float32)
    direction = np.full(u_arr.shape, np.nan, dtype=np.float32)
    if not np.any(valid):
        return speed, direction

    sp_valid = np.hypot(u_arr[valid], v_arr[valid])
    speed[valid] = sp_valid

    moving = valid & (speed >= calm_threshold)
    if np.any(moving):
        deg = (np.degrees(np.arctan2(-u_arr[moving], -v_arr[moving])) + 360.0) % 360.0
        # Map 360.0 cleanly to 0.0 for floating-point consistency.
        deg = np.where(np.isclose(deg, 360.0, atol=1e-4), 0.0, deg)
        direction[moving] = deg.astype(np.float32)

    return speed, direction


def degrees_to_compass(deg: float | None) -> str:
    if deg is None or not math.isfinite(deg):
        return "Calm"
    idx = int((deg % 360.0 + 11.25) // 22.5) % 16
    return COMPASS_16[idx]


class ERA5WindService:
    """Manages Copernicus CDS ERA5 wind retrieval, normalization, and vector queries."""

    def __init__(self, cache_dir: Path, browser_stride: int = 6, upstream_timeout_seconds: float = 45.0) -> None:
        self.cache_dir = Path(cache_dir) / "wind"
        self.nc_dir = self.cache_dir / "nc"
        self.grid_dir = self.cache_dir / "grid"
        self.meta_dir = self.cache_dir / "meta"
        for d in (self.nc_dir, self.grid_dir, self.meta_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.browser_stride = max(1, int(browser_stride))
        self.upstream_timeout_seconds = float(upstream_timeout_seconds)
        self._lock_guard = threading.Lock()
        self._item_locks: dict[str, threading.Lock] = {}
        self._grid_mem_lock = threading.Lock()
        self._grid_mem: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = {}
        self._stac_lock = threading.Lock()
        self._stac_cache: dict[str, Any] | None = None
        self._stac_expires = 0.0

    def _lock_for(self, key: str) -> threading.Lock:
        with self._lock_guard:
            lock = self._item_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._item_locks[key] = lock
            return lock

    @staticmethod
    def validate_request(date_str: str, hour: int | str, level: str = "10m") -> tuple[str, str, dict[str, Any]]:
        lvl = ATMOSPHERIC_LEVELS.get(level)
        if lvl is None:
            raise WindDateUnavailableError(f"Unsupported atmospheric level '{level}'.")
        if not lvl["available"]:
            raise WindDateUnavailableError(
                f"Atmospheric level '{level}' ({lvl['label']}) is architected for a future phase and not yet connected."
            )
        try:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_str.strip()):
                raise ValueError("date must match YYYY-MM-DD")
            d = datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
        except ValueError as exc:
            logger.warning("Invalid ERA5 date request", extra={"event": "data_validation_failure", "dataset": "Copernicus ERA5", "date": date_str, "error": str(exc)})
            raise WindInvalidRequestError(f"Invalid date '{date_str}'; expected YYYY-MM-DD.") from exc
        if d < CDS_MIN_DATE:
            logger.warning("ERA5 date predates dataset", extra={"event": "data_validation_failure", "dataset": "Copernicus ERA5", "date": date_str})
            raise WindInvalidRequestError(f"Date {date_str} predates ERA5 start ({CDS_MIN_DATE.isoformat()}).")
        try:
            hr = int(str(hour).strip())
        except ValueError as exc:
            logger.warning("Invalid ERA5 hour request", extra={"event": "data_validation_failure", "dataset": "Copernicus ERA5", "date": date_str, "error": str(exc)})
            raise WindInvalidRequestError(f"Invalid hour '{hour}'; expected integer 0..23.") from exc
        if not (0 <= hr <= 23):
            logger.warning("ERA5 hour out of range", extra={"event": "data_validation_failure", "dataset": "Copernicus ERA5", "date": date_str})
            raise WindInvalidRequestError(f"Hour {hr} out of range 0..23 UTC.")
        return d.isoformat(), f"{hr:02d}", lvl

    @staticmethod
    def has_cds_credentials() -> tuple[bool, str]:
        """Check standard CDS credential locations without reading/exposing secrets."""
        env_key = os.environ.get("CDSAPI_KEY", "").strip()
        if env_key:
            return True, "CDSAPI_KEY environment variable"
        rc_env = os.environ.get("CDSAPI_RC", "").strip()
        candidates = [Path(rc_env)] if rc_env else []
        candidates.extend([Path.home() / ".cdsapirc", Path(os.environ.get("USERPROFILE", "")) / ".cdsapirc"])
        for p in candidates:
            if p and p.is_file() and p.stat().st_size > 10:
                return True, f"credentials file ({p.name})"
        return False, "missing ~/.cdsapirc and CDSAPI_KEY"

    @staticmethod
    def _atomic_write_bytes(path: Path, data: bytes) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def _nc_path(self, level: str, date_str: str, hh: str) -> Path:
        return self.nc_dir / f"era5_{level}_{date_str}_{hh}.nc"

    def _meta_path(self, level: str, date_str: str, hh: str) -> Path:
        return self.meta_dir / f"era5_{level}_{date_str}_{hh}.json"

    def _grid_cache_path(self, level: str, date_str: str, hh: str) -> Path:
        return self.grid_dir / f"era5_{level}_{date_str}_{hh}_s{self.browser_stride}.json"

    def fetch_cds_collection_info(self) -> dict[str, Any]:
        """Query live CDS STAC catalog for actual ERA5 temporal availability."""
        with self._stac_lock:
            now = time.monotonic()
            if self._stac_cache is not None and now < self._stac_expires:
                return dict(self._stac_cache)

            info: dict[str, Any] = {
                "reachable": False,
                "min_date": CDS_MIN_DATE.isoformat(),
                "max_date": None,
                "max_timestamp_utc": None,
                "error": None,
            }
            try:
                with httpx.Client(timeout=min(5.0, self.upstream_timeout_seconds), follow_redirects=True) as client:
                    resp = client.get(CDS_COLLECTION_URL)
                    resp.raise_for_status()
                    col = resp.json()
                    intervals = (col.get("extent") or {}).get("temporal") or {}
                    bounds = (intervals.get("interval") or [[]])[0]
                    if len(bounds) >= 2 and bounds[0] and bounds[1]:
                        info["min_date"] = str(bounds[0])[:10]
                        info["max_timestamp_utc"] = str(bounds[1])
                        info["max_date"] = str(bounds[1])[:10]
                    info["reachable"] = True
            except Exception as exc:
                info["error"] = str(exc)
                logger.warning("CDS catalog unavailable", extra={"event": "upstream_error", "dataset": "Copernicus ERA5", "error": info["error"]})

            self._stac_cache = info
            self._stac_expires = now + (1800.0 if info["reachable"] else 60.0)
            return dict(info)

    def ensure_wind_file(self, date_str: str, hour: int | str, level: str = "10m") -> tuple[Path, dict[str, Any]]:
        canon_date, hh, lvl = self.validate_request(date_str, hour, level)
        nc_path = self._nc_path(level, canon_date, hh)
        meta_path = self._meta_path(level, canon_date, hh)
        key = f"{level}_{canon_date}_{hh}"

        with self._lock_for(key):
            if nc_path.exists() and nc_path.stat().st_size > 10_000:
                try:
                    self.load_wind_file(nc_path, lvl["u_var"], lvl["v_var"])
                    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
                    logger.info("ERA5 cache hit", extra={"event": "cache_hit", "dataset": "Copernicus ERA5", "date": canon_date, "cache": "netcdf"})
                    return nc_path, meta
                except Exception as exc:
                    logger.warning("Rejecting invalid ERA5 cache file", extra={"event": "data_validation_failure", "dataset": "Copernicus ERA5", "date": canon_date, "cache": "netcdf", "error": str(exc)})
                    nc_path.unlink(missing_ok=True)
                    meta_path.unlink(missing_ok=True)

            logger.info("ERA5 cache miss; checking retrieval availability", extra={"event": "cache_miss", "dataset": "Copernicus ERA5", "date": canon_date, "cache": "netcdf"})

            ok_auth, auth_desc = self.has_cds_credentials()
            if not ok_auth:
                rc_hint = str(Path.home() / ".cdsapirc")
                raise WindAuthRequiredError(
                    "Copernicus CDS API authentication required: create "
                    f"{rc_hint} (url: https://cds.climate.copernicus.eu/api, key: <PAT>) "
                    "or set CDSAPI_KEY, and accept the ERA5 dataset terms at "
                    f"{CDS_DATASET_PAGE}."
                )

            try:
                import cdsapi
            except ImportError as exc:
                raise WindUpstreamError("Backend dependency 'cdsapi' is not installed.") from exc

            year, month, day = canon_date.split("-")
            tmp_dl = nc_path.with_suffix(".dl.tmp")
            request_payload = {
                "product_type": ["reanalysis"],
                "variable": lvl["cds_variables"],
                "year": [year],
                "month": [month],
                "day": [day],
                "time": [f"{hh}:00"],
                "data_format": "netcdf",
                "download_format": "unarchived",
            }
            try:
                client = cdsapi.Client(quiet=True, timeout=self.upstream_timeout_seconds)
                client.retrieve(lvl["cds_dataset"], request_payload, str(tmp_dl))
            except Exception as exc:
                tmp_dl.unlink(missing_ok=True)
                msg = str(exc)
                logger.warning("Copernicus CDS retrieval failed", extra={"event": "upstream_error", "dataset": "Copernicus ERA5", "date": canon_date, "error": msg})
                lower = msg.lower()
                if any(tok in lower for tok in ("401", "403", "unauthorized", "authentication", "licence", "license", "terms")):
                    raise WindAuthRequiredError(
                        f"Copernicus CDS authentication or dataset license check failed: {msg}"
                    ) from exc
                raise WindUpstreamError(f"Copernicus CDS retrieval failed for {canon_date} {hh}:00 UTC: {msg}") from exc

            # Handle zip-wrapped NetCDF payloads if CDS packed multiple expver files.
            if zipfile.is_zipfile(tmp_dl):
                with zipfile.ZipFile(tmp_dl, "r") as zf:
                    nc_members = [n for n in zf.namelist() if n.lower().endswith(".nc")]
                    if not nc_members:
                        tmp_dl.unlink(missing_ok=True)
                        raise WindUpstreamError("CDS returned a ZIP archive containing no NetCDF file.")
                    data_bytes = zf.read(nc_members[0])
                    validation_path = nc_path.with_suffix(".validate.tmp.nc")
                    validation_path.write_bytes(data_bytes)
                    try:
                        self.load_wind_file(validation_path, lvl["u_var"], lvl["v_var"])
                    except Exception:
                        validation_path.unlink(missing_ok=True)
                        raise
                    os.replace(validation_path, nc_path)
                tmp_dl.unlink(missing_ok=True)
            else:
                try:
                    self.load_wind_file(tmp_dl, lvl["u_var"], lvl["v_var"])
                except Exception:
                    tmp_dl.unlink(missing_ok=True)
                    raise
                os.replace(tmp_dl, nc_path)

            provenance = {
                "dataset": lvl["cds_dataset"],
                "level": level,
                "date": canon_date,
                "hour_utc": hh,
                "timestamp_utc": f"{canon_date}T{hh}:00:00Z",
                "auth_source": auth_desc,
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            }
            self._atomic_write_bytes(meta_path, json.dumps(provenance, indent=2).encode("utf-8"))
            logger.info("ERA5 data retrieved and validated", extra={"event": "upstream_retrieval", "dataset": "Copernicus ERA5", "date": canon_date})
            return nc_path, provenance

    @staticmethod
    def load_wind_file(
        file_path: Path, u_var: str = "u10", v_var: str = "v10"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Read ERA5 NetCDF (or GRIB via cfgrib if present) and normalize orientation & variables."""
        suffix = file_path.suffix.lower()
        open_kwargs: dict[str, Any] = {"mask_and_scale": True}
        if suffix in (".grib", ".grb", ".grib2"):
            try:
                import cfgrib  # noqa: F401
            except ImportError as exc:
                raise WindUpstreamError("GRIB file provided, but optional 'cfgrib' / ecCodes driver is unavailable.") from exc
            open_kwargs["engine"] = "cfgrib"

        with xr.open_dataset(file_path, **open_kwargs) as ds:
            data_status = "reanalysis"
            if "expver" in ds.dims:
                expvers = [str(v) for v in ds["expver"].values]
                if "0001" in expvers and "0005" in expvers:
                    ds = ds.sel(expver="0001").combine_first(ds.sel(expver="0005"))
                    data_status = "reanalysis (ERA5 / ERA5T blended)"
                else:
                    ds = ds.isel(expver=0)
                    if expvers and expvers[0] == "0005":
                        data_status = "preliminary_reanalysis (ERA5T)"

            if "valid_time" in ds.dims and "time" not in ds.dims:
                ds = ds.rename({"valid_time": "time"})
            elif "valid_time" in ds.coords and "time" not in ds.coords:
                ds = ds.rename({"valid_time": "time"})

            if u_var not in ds.data_vars or v_var not in ds.data_vars:
                raise WindUpstreamError(
                    f"Required wind variables ({u_var}, {v_var}) missing in dataset: {list(ds.data_vars)}"
                )

            lat_name = "latitude" if "latitude" in ds.coords else "lat"
            lon_name = "longitude" if "longitude" in ds.coords else "lon"
            if lat_name not in ds.coords or lon_name not in ds.coords:
                raise WindUpstreamError(f"Expected latitude/longitude coordinates; found {list(ds.coords)}")

            u_da = ds[u_var].squeeze(drop=True)
            v_da = ds[v_var].squeeze(drop=True)
            if u_da.ndim != 2 or v_da.ndim != 2:
                raise WindUpstreamError(f"Expected 2D spatial wind slice; got u={u_da.dims}, v={v_da.dims}")
            u_units = str(ds[u_var].attrs.get("units", "")).strip().lower().replace(" ", "")
            v_units = str(ds[v_var].attrs.get("units", "")).strip().lower().replace(" ", "")
            valid_units = {"ms-1", "ms**-1", "m/s", "meterpersecond", "meterspersecond"}
            if u_units not in valid_units or v_units not in valid_units:
                raise WindUpstreamError(f"Unexpected wind units u={ds[u_var].attrs.get('units')!r}, v={ds[v_var].attrs.get('units')!r}; expected m/s")

            # Ensure (lat, lon) axis order even if source swapped axes.
            if u_da.dims != (lat_name, lon_name):
                u_da = u_da.transpose(lat_name, lon_name)
                v_da = v_da.transpose(lat_name, lon_name)

            u_arr = np.asarray(u_da.values, dtype=np.float32)
            v_arr = np.asarray(v_da.values, dtype=np.float32)
            lats = np.asarray(ds[lat_name].values, dtype=np.float64)
            lons = np.asarray(ds[lon_name].values, dtype=np.float64)
            units = str(ds[u_var].attrs.get("units", ""))

        if u_arr.shape != v_arr.shape or u_arr.shape != (lats.size, lons.size):
            raise WindUpstreamError("Wind field dimensions do not match each other and their latitude/longitude coordinates")
        if lats.size < 2 or lons.size < 2 or not np.all(np.isfinite(lats)) or not np.all(np.isfinite(lons)):
            raise WindUpstreamError("Latitude/longitude coordinates are empty or non-finite")
        if np.min(lats) < -90 or np.max(lats) > 90 or np.min(lons) < -360 or np.max(lons) > 360:
            raise WindUpstreamError("Wind coordinates fall outside geographic bounds")

        # Normalize longitudes to [-180, +180) ascending.
        lons_pm180 = ((lons + 180.0) % 360.0) - 180.0
        lon_order = np.argsort(lons_pm180, kind="mergesort")
        lons_sorted = lons_pm180[lon_order]
        u_arr = u_arr[:, lon_order]
        v_arr = v_arr[:, lon_order]

        # Normalize latitudes descending (+90 -> -90) top-to-bottom.
        if len(lats) > 1 and lats[0] < lats[-1]:
            lat_order = np.arange(len(lats) - 1, -1, -1)
            lats = lats[lat_order]
            u_arr = u_arr[lat_order, :]
            v_arr = v_arr[lat_order, :]

        meta = {
            "units": "m/s" if "m" in units and "s" in units else units,
            "raw_units": units,
            "data_status": data_status,
            "lat_res_deg": round(float(abs(lats[1] - lats[0])), 4) if len(lats) > 1 else None,
            "lon_res_deg": round(float(abs(lons_sorted[1] - lons_sorted[0])), 4) if len(lons_sorted) > 1 else None,
        }
        return u_arr, v_arr, lats, lons_sorted, meta

    def _get_loaded_field(
        self, level: str, date_str: str, hh: str, nc_path: Path, u_var: str, v_var: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        key = f"{level}_{date_str}_{hh}"
        with self._grid_mem_lock:
            cached = self._grid_mem.get(key)
            if cached is not None:
                return cached
            loaded = self.load_wind_file(nc_path, u_var=u_var, v_var=v_var)
            if len(self._grid_mem) >= 4:
                self._grid_mem.pop(next(iter(self._grid_mem)), None)
            self._grid_mem[key] = loaded
            return loaded

    def get_grid_payload(self, date_str: str, hour: int | str, level: str = "10m") -> dict[str, Any]:
        canon_date, hh, lvl = self.validate_request(date_str, hour, level)
        nc_path, provenance = self.ensure_wind_file(canon_date, hh, level)
        grid_path = self._grid_cache_path(level, canon_date, hh)

        if grid_path.exists() and grid_path.stat().st_size > 1000:
            return json.loads(grid_path.read_text(encoding="utf-8"))

        u_arr, v_arr, lats, lons_sorted, file_meta = self._get_loaded_field(
            level, canon_date, hh, nc_path, lvl["u_var"], lvl["v_var"]
        )
        s = self.browser_stride
        lats_sub = lats[::s]
        lons_sub = lons_sorted[::s]
        u_sub = u_arr[::s, ::s]
        v_sub = v_arr[::s, ::s]
        speed_sub, dir_sub = compute_wind_speed_and_direction(u_sub, v_sub)

        def to_json_matrix(arr: np.ndarray, decimals: int = 2) -> list[list[float | None]]:
            rows = []
            for r in arr:
                rows.append([round(float(x), decimals) if np.isfinite(x) else None for x in r])
            return rows

        valid_speed = speed_sub[np.isfinite(speed_sub)]
        payload = {
            "dataset": "Copernicus CDS · ERA5 Reanalysis",
            "dataset_id": lvl["cds_dataset"],
            "level": level,
            "level_label": lvl["label"],
            "variables": {"u": lvl["u_var"], "v": lvl["v_var"]},
            "units": "m/s",
            "direction_convention": "meteorological_from_deg (0/360=N, 90=E, 180=S, 270=W)",
            "timestamp_utc": f"{canon_date}T{hh}:00:00Z",
            "date": canon_date,
            "hour_utc": hh,
            "data_status": provenance.get("data_status") or file_meta["data_status"],
            "source_resolution_deg": file_meta["lon_res_deg"],
            "grid_resolution_deg": round(float(abs(lons_sub[1] - lons_sub[0])), 3) if len(lons_sub) > 1 else None,
            "shape": {"lat": len(lats_sub), "lon": len(lons_sub)},
            "lat": [round(float(x), 3) for x in lats_sub],
            "lon": [round(float(x), 3) for x in lons_sub],
            "u10": to_json_matrix(u_sub, 2),
            "v10": to_json_matrix(v_sub, 2),
            "speed_ms": to_json_matrix(speed_sub, 2),
            "direction_deg": to_json_matrix(dir_sub, 1),
            "stats": {
                "valid_cells": int(valid_speed.size),
                "total_cells": int(speed_sub.size),
                "max_speed_ms": round(float(np.max(valid_speed)), 2) if valid_speed.size else None,
            },
        }
        self._atomic_write_bytes(grid_path, json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        return payload

    def lookup_value(self, lat: float, lon: float, date_str: str, hour: int | str, level: str = "10m") -> dict[str, Any]:
        if not (-90.0 <= lat <= 90.0):
            raise WindDateUnavailableError(f"Latitude {lat} out of bounds [-90, 90].")
        canon_date, hh, lvl = self.validate_request(date_str, hour, level)
        lon_norm = ((float(lon) + 180.0) % 360.0) - 180.0

        nc_path, provenance = self.ensure_wind_file(canon_date, hh, level)
        u_arr, v_arr, lats, lons_sorted, file_meta = self._get_loaded_field(
            level, canon_date, hh, nc_path, lvl["u_var"], lvl["v_var"]
        )

        i_lat = int(np.argmin(np.abs(lats - lat)))
        lon_diff = np.abs(((lons_sorted - lon_norm + 180.0) % 360.0) - 180.0)
        i_lon = int(np.argmin(lon_diff))

        u_val = float(u_arr[i_lat, i_lon])
        v_val = float(v_arr[i_lat, i_lon])
        valid = math.isfinite(u_val) and math.isfinite(v_val)

        if valid:
            sp_arr, dir_arr = compute_wind_speed_and_direction(np.array([u_val]), np.array([v_val]))
            speed_val = round(float(sp_arr[0]), 2)
            dir_val = round(float(dir_arr[0]), 1) if math.isfinite(float(dir_arr[0])) else None
            compass = degrees_to_compass(dir_val)
        else:
            speed_val = None
            dir_val = None
            compass = None

        return {
            "dataset": "Copernicus CDS · ERA5 Reanalysis",
            "level": level,
            "timestamp_utc": f"{canon_date}T{hh}:00:00Z",
            "date": canon_date,
            "hour_utc": hh,
            "data_status": provenance.get("data_status") or file_meta["data_status"],
            "units": "m/s",
            "direction_convention": "Meteorological FROM-direction (0°/360°=N, 90°=E, 180°=S, 270°=W)",
            "requested": {"lat": round(float(lat), 4), "lon": round(lon_norm, 4)},
            "grid_cell": {"lat": round(float(lats[i_lat]), 3), "lon": round(float(lons_sorted[i_lon]), 3)},
            "missing": not valid,
            "u10": round(u_val, 2) if valid else None,
            "v10": round(v_val, 2) if valid else None,
            "wind_speed_ms": speed_val,
            "wind_direction_deg": dir_val,
            "compass": compass,
            "message": (
                f"ERA5 10 m wind: {speed_val:.2f} m/s from {compass}"
                + (f" ({dir_val:.0f}°)" if dir_val is not None else "")
                if valid
                else "Missing or masked ERA5 wind cell at this coordinate."
            ),
        }

    def list_retrieved_timestamps(self, level: str = "10m") -> list[dict[str, str]]:
        items = []
        for p in sorted(self.nc_dir.glob(f"era5_{level}_*.nc")):
            m = _CACHE_FILE_RE.match(p.name)
            if m and p.stat().st_size > 10_000:
                items.append({
                    "level": m.group(1),
                    "date": m.group(2),
                    "hour_utc": m.group(3),
                    "timestamp_utc": f"{m.group(2)}T{m.group(3)}:00:00Z",
                })
        return items

    def get_dates_payload(self) -> dict[str, Any]:
        stac = self.fetch_cds_collection_info()
        retrieved = self.list_retrieved_timestamps("10m")
        ok_auth, auth_desc = self.has_cds_credentials()
        retrieved_dates = sorted({r["date"] for r in retrieved})

        payload: dict[str, Any] = {
            "dataset": "Copernicus CDS · ERA5 Reanalysis",
            "dataset_id": "reanalysis-era5-single-levels",
            "data_status": "reanalysis (not live weather; ~5 day CDS latency)",
            "auth_configured": ok_auth,
            "auth_detail": auth_desc if ok_auth else (
                "CDS API credentials missing (~/.cdsapirc or CDSAPI_KEY). Configure personal access token at cds.climate.copernicus.eu."
            ),
            "archive_range": {
                "min_date": stac["min_date"],
                "max_date": stac["max_date"],
                "max_timestamp_utc": stac["max_timestamp_utc"],
                "cds_catalog_reachable": stac["reachable"],
                "cds_catalog_error": stac["error"],
            },
            "valid_hours_utc": [f"{h:02d}" for h in range(24)],
            "retrieved_timestamps": retrieved,
            "retrieved_dates": retrieved_dates,
            "has_retrieved_data": len(retrieved) > 0,
            "availability_status": "cached_data_available" if retrieved else ("credentials_configured_no_cached_data" if ok_auth else "unavailable_missing_credentials_and_cached_data"),
        }
        return payload

    def get_metadata_payload(self) -> dict[str, Any]:
        stac = self.fetch_cds_collection_info()
        ok_auth, auth_desc = self.has_cds_credentials()
        return {
            "dataset": "Copernicus CDS · ERA5 Hourly Data on Single Levels (1940–present)",
            "short_name": "Copernicus ERA5 Reanalysis",
            "dataset_id": "reanalysis-era5-single-levels",
            "data_status": "reanalysis",
            "latency_note": "ERA5 is climate reanalysis (not live weather), typically updated behind real time (~5 days).",
            "variables": [
                {"id": "u10", "cds_name": "10m_u_component_of_wind", "meaning": "Eastward wind component at 10 m", "units": "m/s"},
                {"id": "v10", "cds_name": "10m_v_component_of_wind", "meaning": "Northward wind component at 10 m", "units": "m/s"},
            ],
            "derived_metrics": {
                "wind_speed_ms": "sqrt(u10^2 + v10^2)",
                "wind_direction_deg": "Meteorological FROM-direction: (atan2(-u10, -v10) * 180/pi + 360) % 360",
            },
            "levels": list(ATMOSPHERIC_LEVELS.values()),
            "archive_extent": {
                "min_date": stac["min_date"],
                "max_date": stac["max_date"],
                "max_timestamp_utc": stac["max_timestamp_utc"],
                "cds_catalog_reachable": stac["reachable"],
            },
            "auth_configured": ok_auth,
            "availability_status": "cached_data_available" if self.list_retrieved_timestamps("10m") else ("credentials_configured_no_cached_data" if ok_auth else "unavailable_missing_credentials_and_cached_data"),
            "auth_status": "configured" if ok_auth else "missing_credentials",
            "auth_message": None if ok_auth else (
                "Configure ~/.cdsapirc or CDSAPI_KEY with your Copernicus CDS Personal Access Token to enable live ERA5 retrieval."
            ),
            "visual_scale_ms": WIND_SPEED_STOPS_MS,
            "sources": {
                "dataset_page": CDS_DATASET_PAGE,
                "stac_collection": CDS_COLLECTION_URL,
            },
        }
