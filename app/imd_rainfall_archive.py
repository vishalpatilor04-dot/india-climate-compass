"""Manifest-gated, one-year-at-a-time access to verified IMD rainfall files."""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from .imd_rainfall_service import IMDRainfallDataset, RainfallDatasetError


class ArchiveError(ValueError):
    pass


@dataclass(frozen=True)
class ArchiveCoverage:
    verified_years: tuple[int, ...]
    unavailable_years: tuple[int, ...]
    unverified_years: tuple[int, ...]


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class IMDRainfallArchive:
    """Open verified annual files on demand; never holds the archive in RAM."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.manifest_path = self.root / "manifest.json"
        self.reload()

    def reload(self) -> None:
        try:
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self.entries = {int(item["year"]): item for item in self.manifest["years"]}
            self._dataset_cache: OrderedDict[int, tuple[int, int, IMDRainfallDataset]] = OrderedDict()
        except Exception as exc:
            raise ArchiveError(f"Cannot read archive manifest {self.manifest_path}: {exc}") from exc

    @property
    def coverage(self) -> ArchiveCoverage:
        verified = tuple(sorted(y for y, e in self.entries.items() if e["status"] == "verified"))
        unavailable = tuple(sorted(y for y, e in self.entries.items() if e["status"] == "unavailable"))
        unverified = tuple(sorted(y for y, e in self.entries.items() if e["status"] not in {"verified", "unavailable"}))
        return ArchiveCoverage(verified, unavailable, unverified)

    @property
    def available_verified_years(self) -> tuple[int, ...]:
        """Manifest-verified files present on disk; checksum is checked on open."""
        return tuple(sorted(y for y, e in self.entries.items()
                            if e.get("status") == "verified"
                            and (self.root / "raw" / str(e.get("filename", ""))).is_file()))

    def open_year(self, year: int) -> IMDRainfallDataset:
        entry = self.entries.get(int(year))
        if not entry or entry.get("status") != "verified":
            raise ArchiveError(f"Year {year} is not verified in the archive")
        path = self.root / "raw" / entry["filename"]
        if not path.is_file():
            raise ArchiveError(f"Verified file missing or checksum changed for {year}")
        stat = path.stat()
        cached = self._dataset_cache.get(int(year))
        if cached is not None and cached[0] == stat.st_size and cached[1] == stat.st_mtime_ns:
            self._dataset_cache.move_to_end(int(year))
            return cached[2]
        if _checksum(path) != entry.get("sha256"):
            raise ArchiveError(f"Verified file missing or checksum changed for {year}")
        dataset = IMDRainfallDataset.open(path)
        expected_start, expected_end = date(year, 1, 1), date(year, 12, 31)
        if dataset.metadata.date_start != expected_start or dataset.metadata.date_end != expected_end:
            raise ArchiveError(f"Year {year} does not cover its complete calendar year")
        self._dataset_cache[int(year)] = (stat.st_size, stat.st_mtime_ns, dataset)
        self._dataset_cache.move_to_end(int(year))
        while len(self._dataset_cache) > 2:
            self._dataset_cache.popitem(last=False)
        return dataset

    def query_grid_cell(self, latitude: float, longitude: float, day: date | str, *, lookup: str = "nearest"):
        normalized = date.fromisoformat(day) if isinstance(day, str) else day
        return self.open_year(normalized.year).query_grid_cell(latitude, longitude, normalized, method=lookup)

    def aggregate(self, start: date, end: date, *, statistic: str = "total", cell: tuple[int, int] | None = None):
        """Aggregate across years; missing years/dates or missing cell values remain missing."""
        if end < start:
            raise ValueError("end must not precede start")
        if statistic not in {"total", "mean_daily"}:
            raise ValueError("statistic must be total or mean_daily")
        expected = (end - start).days + 1
        years = range(start.year, end.year + 1)
        missing_dates = []
        if cell is None:
            shape = (129, 135)
            sums = np.zeros(shape, dtype=np.float64)
            valid = np.zeros(shape, dtype=np.uint32)
        else:
            sums = 0.0
            valid = 0
        for year in years:
            entry = self.entries.get(year)
            if not entry or entry.get("status") != "verified":
                left, right = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
                missing_dates.extend(date.fromordinal(n) for n in range(left.toordinal(), right.toordinal() + 1))
                continue
            ds = self.open_year(year)
            left, right = max(start, ds.metadata.date_start), min(end, ds.metadata.date_end)
            if right < left:
                continue
            indices = [ds._date_indices.get(date.fromordinal(n)) for n in range(left.toordinal(), right.toordinal() + 1)]
            present = [idx for idx in indices if idx is not None]
            missing_dates.extend(date.fromordinal(left.toordinal() + n) for n, idx in enumerate(indices) if idx is None)
            if cell is None:
                if present:
                    block = ds.values_mm[present]
                    sums += np.ma.sum(block, axis=0, dtype=np.float64).filled(0.0)
                    valid += np.sum(~np.ma.getmaskarray(block), axis=0, dtype=np.uint32)
            else:
                lat_i, lon_i = cell
                if not (0 <= lat_i < len(ds.latitude) and 0 <= lon_i < len(ds.longitude)):
                    raise ValueError("grid cell indices outside dataset")
                if present:
                    block = ds.values_mm[present, lat_i, lon_i]
                    sums += float(np.ma.sum(block, dtype=np.float64))
                    valid += int(np.ma.count(block))
        if cell is None:
            values = sums if statistic == "total" else sums / expected
            cell_complete = (valid == expected) & (not missing_dates)
            values = np.ma.array(values, mask=~cell_complete)
        else:
            values = sums if statistic == "total" else sums / expected
            if valid != expected or missing_dates:
                values = np.ma.masked
        complete = cell_complete if cell is None else (valid == expected and not missing_dates)
        return {"start": start, "end": end, "statistic": statistic, "units": "mm" if statistic == "total" else "mm/day", "values": values, "expected_days": expected, "valid_days": valid, "missing_dates": tuple(sorted(set(missing_dates))), "complete": complete}

    def normal(self, start_year: int, end_year: int, *, period: str = "annual", minimum_year_fraction: float = 0.8):
        """App-defined monthly/JJAS/annual normal; requires >=30-year reference span."""
        if start_year > end_year:
            raise ValueError("normal start_year must not exceed end_year")
        if end_year - start_year + 1 < 30:
            raise ArchiveError("A climate normal requires a reference period of at least 30 years")
        if not 0 < minimum_year_fraction <= 1:
            raise ValueError("minimum_year_fraction must be in (0, 1]")
        if period not in {"annual", "jjas", "monthly"}:
            raise ValueError("period must be annual, jjas, or monthly")
        outputs, used = [], []
        for y in range(start_year, end_year + 1):
            if self.entries.get(y, {}).get("status") != "verified":
                continue
            ds = self.open_year(y)
            if period == "annual":
                result = ds.annual_rainfall(y)
            elif period == "jjas":
                result = ds.monsoon_rainfall(y)
            else:
                result = [ds.monthly_rainfall(y, m) for m in range(1, 13)]
            outputs.append(result)
            used.append(y)
        minimum = int(np.ceil((end_year - start_year + 1) * minimum_year_fraction))
        if len(used) < minimum:
            raise ArchiveError(f"Insufficient verified years: {len(used)} available; {minimum} required")
        # Only complete annual products enter the ensemble; incomplete cells stay masked.
        arrays = []
        for result in outputs:
            seq = result if period == "monthly" else [result]
            arrays.append([np.ma.array(x.values_mm, mask=np.ma.getmaskarray(x.values_mm) | ~x.complete_cells) for x in seq])
        count = np.zeros((12,) + arrays[0][0].shape, dtype=np.uint16) if period == "monthly" else np.zeros(arrays[0][0].shape, dtype=np.uint16)
        mean = []
        slots = range(12) if period == "monthly" else range(1)
        for i in slots:
            stack = np.ma.stack([a[i] for a in arrays])
            count_i = np.sum(~np.ma.getmaskarray(stack), axis=0)
            valid_mean = np.ma.mean(stack, axis=0)
            valid_mean = np.ma.array(valid_mean, mask=np.ma.getmaskarray(valid_mean) | (count_i < minimum))
            mean.append(valid_mean)
            if period == "monthly": count[i] = count_i
            else: count = count_i
        return {"period": period, "reference_years": [start_year, end_year], "available_year_count": len(used), "valid_years": used, "minimum_years_per_cell": minimum, "year_fraction_threshold": minimum_year_fraction, "units": "mm", "values_mm": mean if period == "monthly" else mean[0], "valid_year_count_by_cell": count, "source": "IMD daily gridded rainfall 0.25 degree", "method": "Unweighted arithmetic mean of complete same-period calendar-year totals; incomplete years/cells masked; app-defined, not an official IMD normal."}
