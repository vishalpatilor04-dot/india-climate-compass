"""NOAA CPC RONI and ONI retrieval, parsing, cache and event classification."""
from __future__ import annotations

import json
import logging
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

RONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt"
ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
RONI_PAGE = "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/"
ONI_PAGE = "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/oni/v6/"
SEASONS = ("DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ")
SEASON_CENTER_MONTH = {season: i + 1 for i, season in enumerate(SEASONS)}
logger = logging.getLogger("vcc.data.enso")


class EnsoIndexError(RuntimeError):
    """NOAA index retrieval or validation failed."""


def parse_cpc_index(text: str, index_name: str) -> list[dict[str, Any]]:
    """Parse CPC fixed-column whitespace ASCII rows without scraping HTML."""
    if index_name not in {"RONI", "ONI"}:
        raise ValueError("index_name must be RONI or ONI")
    lines = [line.strip().lstrip("\ufeff") for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("NOAA index file is empty")
    expected_header = ["SEAS", "YR", "ANOM"] if index_name == "RONI" else ["SEAS", "YR", "TOTAL", "ANOM"]
    if lines[0].upper().split() != expected_header:
        raise ValueError(f"Unexpected {index_name} ASCII header: {lines[0]!r}")
    parsed: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for line_number, line in enumerate(lines[1:], start=2):
        parts = line.split()
        if len(parts) != len(expected_header) or parts[0].upper() not in SEASONS:
            raise ValueError(f"Malformed {index_name} row at line {line_number}")
        try:
            season, year = parts[0].upper(), int(parts[1])
            anomaly = float(parts[-1])
            total = float(parts[2]) if index_name == "ONI" else None
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Malformed numeric field in {index_name} row {line_number}") from exc
        if year < 1950 or year > datetime.now(timezone.utc).year + 1:
            raise ValueError(f"Implausible year in {index_name} row {line_number}")
        if not math.isfinite(anomaly) or abs(anomaly) > 5 or (total is not None and (not math.isfinite(total) or not 10 <= total <= 40)):
            raise ValueError(f"Implausible numeric value in {index_name} row {line_number}")
        key = (year, season)
        if key in seen:
            raise ValueError(f"Duplicate {index_name} period {season} {year}")
        seen.add(key)
        item = {"year": year, "season": season, "anomaly_c": anomaly}
        if total is not None:
            item["mean_sst_c"] = total
        parsed.append(item)
    if len(parsed) < 500:
        raise ValueError(f"Incomplete {index_name} file: only {len(parsed)} seasons")
    parsed.sort(key=lambda row: (row["year"], SEASON_CENTER_MONTH[row["season"]]))
    for earlier, later in zip(parsed, parsed[1:]):
        if (earlier["year"], SEASON_CENTER_MONTH[earlier["season"]]) >= (later["year"], SEASON_CENTER_MONTH[later["season"]]):
            raise ValueError(f"Unordered {index_name} seasons")
    return parsed


def classify_periods(rows: list[dict[str, Any]], threshold_c: float = 0.5, minimum_seasons: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply CPC-style +/-0.5 C and five-overlapping-season event duration."""
    if not 0 < threshold_c <= 2 or minimum_seasons < 1:
        raise ValueError("invalid event classification parameters")
    candidates = []
    for row in rows:
        value = row["anomaly_c"]
        sign = "el_nino" if value >= threshold_c else "la_nina" if value <= -threshold_c else None
        candidates.append(sign)
    accepted: list[dict[str, Any]] = [dict(row, phase="neutral", event_id=None) for row in rows]
    events: list[dict[str, Any]] = []
    i = 0
    while i < len(rows):
        phase = candidates[i]
        if phase is None:
            i += 1
            continue
        j = i + 1
        while j < len(rows) and candidates[j] == phase and _consecutive(rows[j - 1], rows[j]):
            j += 1
        if j - i >= minimum_seasons:
            event_id = f"{phase}_{rows[i]['year']}_{rows[i]['season']}"
            run = rows[i:j]
            peak = max(run, key=lambda record: abs(record["anomaly_c"]))
            for pos in range(i, j):
                accepted[pos]["phase"] = phase
                accepted[pos]["event_id"] = event_id
            events.append({
                "id": event_id,
                "phase": phase,
                "label": "El Niño" if phase == "el_nino" else "La Niña",
                "start": {"year": rows[i]["year"], "season": rows[i]["season"]},
                "end": {"year": rows[j - 1]["year"], "season": rows[j - 1]["season"]},
                "season_count": j - i,
                "peak": {"year": peak["year"], "season": peak["season"], "value_c": peak["anomaly_c"]},
                "ongoing": j == len(rows),
            })
        i = j
    return accepted, events


class NOAAEnsoService:
    """Fetch official CPC files with an atomic local cache and stale-cache fallback."""
    SOURCES = {
        "roni": {"name": "NOAA CPC Relative Oceanic Niño Index (RONI)", "url": RONI_URL, "page_url": RONI_PAGE, "dataset": "ERSST.v6", "baseline": "1991–2020 relative tropical mean-adjusted"},
        "oni": {"name": "NOAA CPC Oceanic Niño Index (ONI)", "url": ONI_URL, "page_url": ONI_PAGE, "dataset": "ERSST.v6", "baseline": "centered 30-year base periods updated every five years"},
    }

    def __init__(self, cache_dir: Path, timeout_seconds: float = 45.0, refresh_seconds: float = 21600.0):
        self.cache_dir = Path(cache_dir) / "enso"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout_seconds
        self.refresh_seconds = refresh_seconds

    def _atomic_write(self, path: Path, content: bytes) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)

    def _load_source(self, key: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        source = self.SOURCES[key]
        data_path = self.cache_dir / f"{key}.ascii.txt"
        meta_path = self.cache_dir / f"{key}.meta.json"
        try:
            metadata = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
        except (OSError, ValueError):
            metadata = {}
        age = time.time() - float(metadata.get("retrieved_epoch", 0))
        if data_path.exists() and age <= self.refresh_seconds:
            rows = parse_cpc_index(data_path.read_text("utf-8"), key.upper())
            return rows, {**metadata, "cache_status": "fresh_cache"}

        network_error = None
        try:
            response = requests.get(source["url"], timeout=self.timeout, headers={"User-Agent": "IndiaClimateCompass/1.0 (scientific demo; NOAA CPC data client)"})
            response.raise_for_status()
            body = response.content
            parsed = parse_cpc_index(body.decode("utf-8-sig"), key.upper())
            retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
            new_meta = {
                "retrieved_at": retrieved,
                "retrieved_epoch": time.time(),
                "last_modified": response.headers.get("Last-Modified"),
                "etag": response.headers.get("ETag"),
                "cache_status": "live",
                "source_url": source["url"],
            }
            self._atomic_write(data_path, body)
            self._atomic_write(meta_path, json.dumps(new_meta, indent=2).encode("utf-8"))
            return parsed, new_meta
        except Exception as exc:
            network_error = str(exc)
            logger.warning("NOAA CPC ENSO index retrieval failed", extra={"event": "upstream_error", "dataset": source["name"], "error": network_error})
        if data_path.exists():
            try:
                rows = parse_cpc_index(data_path.read_text("utf-8-sig"), key.upper())
                return rows, {**metadata, "cache_status": "stale_cache", "upstream_error": network_error}
            except Exception as exc:
                logger.error("Rejecting invalid cached CPC ENSO file", extra={"event": "data_validation_failure", "dataset": source["name"], "error": str(exc)})
        raise EnsoIndexError(f"{source['name']} unavailable: {network_error or 'no valid cached file'}")

    def get_indices(self) -> dict[str, Any]:
        result: dict[str, Any] = {"indices": {}, "sources": {}, "methodology": {
            "roni": "NOAA CPC 3-month running mean of ERSST.v6 Niño 3.4 anomalies minus the 20°N–20°S tropical mean, variance-adjusted; official index for current ENSO monitoring/prediction.",
            "oni": "NOAA CPC 3-month running mean ERSST.v6 Niño 3.4 anomaly using centered 30-year base periods; historical comparison series.",
            "classification": "Warm/cold season values require at least five consecutive overlapping seasons at or beyond +/-0.5 °C; neutral labels are values outside an accepted event run.",
        }}
        for key in ("roni", "oni"):
            try:
                rows, meta = self._load_source(key)
                classified, events = classify_periods(rows)
                source = self.SOURCES[key]
                result["indices"][key] = classified
                result["sources"][key] = {
                    "available": True,
                    "name": source["name"],
                    "dataset": source["dataset"],
                    "baseline": source["baseline"],
                    "url": source["url"],
                    "page_url": source["page_url"],
                    "first_period": {"year": rows[0]["year"], "season": rows[0]["season"]},
                    "latest_period": {"year": rows[-1]["year"], "season": rows[-1]["season"]},
                    "publication_date": meta.get("last_modified"),
                    "retrieved_at": meta.get("retrieved_at"),
                    "cache_status": meta.get("cache_status"),
                    "upstream_error": meta.get("upstream_error"),
                    "events": events,
                }
            except EnsoIndexError as exc:
                result["indices"][key] = []
                result["sources"][key] = {"available": False, "name": self.SOURCES[key]["name"], "url": self.SOURCES[key]["url"], "page_url": self.SOURCES[key]["page_url"], "error": str(exc)}
        if not any(source.get("available") for source in result["sources"].values()):
            raise EnsoIndexError("NOAA CPC RONI and ONI are unavailable; no verified cache is present")
        latest_roni = result["indices"]["roni"][-1] if result["indices"]["roni"] else None
        latest_oni = result["indices"]["oni"][-1] if result["indices"]["oni"] else None
        result["latest"] = {"roni": latest_roni, "oni": latest_oni}
        result["neutral_periods"] = _neutral_periods(result["indices"]["roni"])
        return result


def _neutral_periods(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    periods: list[dict[str, Any]] = []
    start = None
    last = None
    for row in rows:
        marker = {"year": row["year"], "season": row["season"]}
        if row.get("phase") != "neutral":
            if start is not None and last is not None:
                periods.append({"phase": "neutral", "start": start, "end": last, "season_count": _period_distance(start, last) + 1})
            start = last = None
            continue
        if last is not None and not _consecutive(last, marker):
            periods.append({"phase": "neutral", "start": start, "end": last, "season_count": _period_distance(start, last) + 1})
            start = None
        if start is None:
            start = marker
        last = marker
    if start is not None and last is not None:
        periods.append({"phase": "neutral", "start": start, "end": last, "season_count": _period_distance(start, last) + 1})
    return periods


def _period_distance(start: dict[str, Any], end: dict[str, Any]) -> int:
    return (int(end["year"]) - int(start["year"])) * 12 + SEASON_CENTER_MONTH[end["season"]] - SEASON_CENTER_MONTH[start["season"]]


def _consecutive(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_marker = (int(left["year"]) * 12 + SEASON_CENTER_MONTH[left["season"]])
    right_marker = (int(right["year"]) * 12 + SEASON_CENTER_MONTH[right["season"]])
    return right_marker - left_marker == 1
