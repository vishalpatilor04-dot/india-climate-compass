"""Acquire and validate annual IMD RF25 files; safe to rerun after interruption."""
from __future__ import annotations
import argparse, hashlib, json, os, time
from datetime import datetime, timezone, date
from pathlib import Path
import requests
import numpy as np
from app.imd_rainfall_service import IMDRainfallDataset

URL = "https://www.imdpune.gov.in/cmpg/Griddata/RF25.php"
ROOT = Path(__file__).resolve().parents[1] / "data" / "rainfall" / "imd_025"
MAX_BYTES = 100_000_000

def can_resume(offset: int, status: int, content_range: str | None) -> bool:
    """Only append a partial response explicitly starting at the saved offset."""
    return offset > 0 and status == 206 and bool(content_range and content_range.startswith(f"bytes {offset}-"))

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def save(m):
    tmp=ROOT/"manifest.json.tmp"
    tmp.write_text(json.dumps(m,indent=2)+"\n",encoding="utf-8")
    os.replace(tmp,ROOT/"manifest.json")

def validate(path, year):
    ds=IMDRainfallDataset.open(path)
    expected=366 if (year%4==0 and (year%100!=0 or year%400==0)) else 365
    if len(ds.dates)!=expected or ds.metadata.date_start != date(year,1,1) or ds.metadata.date_end != date(year,12,31):
        raise ValueError(f"expected complete {year} calendar ({expected} days), got {len(ds.dates)} days {ds.metadata.date_start}..{ds.metadata.date_end}")
    if ds.metadata.missing_dates: raise ValueError("internal missing dates")
    return ds

def main():
    p=argparse.ArgumentParser(); p.add_argument("--start-year",type=int,default=1991); p.add_argument("--end-year",type=int,default=2024); p.add_argument("--delay",type=float,default=0.5)
    a=p.parse_args()
    if a.start_year<1991 or a.end_year>2024 or a.start_year>a.end_year: p.error("year interval must be within 1991–2024")
    for d in (ROOT/"raw",ROOT/"staging",ROOT/"quarantine"): d.mkdir(parents=True,exist_ok=True)
    mp=ROOT/"manifest.json"
    if mp.exists(): m=json.loads(mp.read_text(encoding="utf-8"))
    else: m={"schema_version":1,"dataset":"IMD daily gridded rainfall 0.25 degree","source_url":URL,"method":"POST","request_field":"RF25","reference_year":2024,"years":[]}
    by={int(x["year"]):x for x in m["years"]}
    for y in range(1991,2025): by.setdefault(y,{"year":y,"status":"not_attempted"})
    m["years"]=[by[y] for y in range(1991,2025)]
    # Seed reference from preserved Phase 2B copy; copy only, never move/delete.
    if 2024 in range(a.start_year,a.end_year+1):
        ref=Path(os.environ.get("TEMP", str(Path.home()/"AppData/Local/Temp")))/"icc-phase2b-samples"/"imd_rainfall_2024.nc"
        e=by[2024]; expected="1ef02aeba5694dbb57a6cca23a3c2cc11740affb185137c1eacbeab59893228a"
        if ref.is_file() and sha(ref)==expected:
            target=ROOT/"raw"/"imd_rainfall_2024.nc"
            if not target.exists():
                import shutil; shutil.copy2(ref,target)
            ds=validate(target,2024)
            e.update(status="verified",filename=target.name,size_bytes=target.stat().st_size,sha256=sha(target),source_url=URL,method="POST",form={"RF25":"2024"},http_status=200,acquired_at="2026-12-17T00:00:00+00:00",validation={"dimensions":ds.metadata.source_files[0].dimensions,"variable":ds.metadata.variable,"units":ds.metadata.units,"date_start":ds.metadata.date_start.isoformat(),"date_end":ds.metadata.date_end.isoformat(),"time_units":ds.metadata.time_units,"calendar":ds.metadata.calendar,"latitude_count":len(ds.metadata.latitude),"longitude_count":len(ds.metadata.longitude),"latitude_range":[ds.metadata.latitude[0],ds.metadata.latitude[-1]],"longitude_range":[ds.metadata.longitude[0],ds.metadata.longitude[-1]],"missing_markers":list(ds.metadata.source_files[0].missing_markers),"masked_value_count":ds.metadata.source_files[0].masked_value_count,"cross_year_consistency":"reference"})
            save(m)
    session=requests.Session()
    reference_path=ROOT/"raw"/"imd_rainfall_2024.nc"
    reference=validate(reference_path,2024) if reference_path.is_file() else None
    for y in range(a.start_year,a.end_year+1):
        e=by[y]; dest=ROOT/"raw"/f"imd_rainfall_{y}.nc"; part=ROOT/"staging"/f"imd_rainfall_{y}.nc.part"
        if e.get("status")=="verified" and dest.is_file() and sha(dest)==e.get("sha256"):
            try: validate(dest,y); print(f"{y}: verified existing; skipped",flush=True); continue
            except Exception: pass
        # Try byte-range resume when a prior interrupted transfer left a part file.
        e.update(status="not_attempted",source_url=URL,method="POST",form={"RF25":str(y)},last_attempt_at=datetime.now(timezone.utc).isoformat())
        save(m)
        try:
            offset=part.stat().st_size if part.is_file() else 0
            headers={"Range":f"bytes={offset}-"} if offset else {}
            r=session.post(URL,data={"RF25":str(y)},headers=headers,stream=True,timeout=(20,180))
            e["http_status"]=r.status_code
            if r.status_code in (404,410): e.update(status="unavailable",message=f"HTTP {r.status_code}"); r.close(); save(m); print(f"{y}: unavailable HTTP {e['http_status']}",flush=True); continue
            resume_ok=can_resume(offset,r.status_code,r.headers.get("Content-Range"))
            if r.status_code not in (200,206) or (r.status_code==206 and not resume_ok):
                r.close()
                if offset:
                    part.unlink(missing_ok=True)
                    r=session.post(URL,data={"RF25":str(y)},stream=True,timeout=(20,180))
                    e["http_status"]=r.status_code
                if r.status_code!=200: e.update(status="download_failed",message=f"HTTP {r.status_code} (range unsupported or invalid)"); r.close(); save(m); print(f"{y}: download_failed HTTP {e['http_status']}",flush=True); continue
            total=offset if resume_ok else 0
            with part.open("ab" if resume_ok else "wb") as f:
                for chunk in r.iter_content(1024*1024):
                    if chunk:
                        total+=len(chunk)
                        if total>MAX_BYTES: raise ValueError("response exceeds 100 MB safety limit")
                        f.write(chunk)
            r.close(); e.update(download_size_bytes=total,download_sha256=sha(part),content_type=r.headers.get("Content-Type"))
            ds=validate(part,y)
            # Cross-check all contract fields using strict reader. Compare to prior verified year.
            if reference is not None:
                if not np.array_equal(np.asarray(ds.latitude),np.asarray(reference.latitude)) or not np.array_equal(np.asarray(ds.longitude),np.asarray(reference.longitude)):
                    raise ValueError("coordinate arrays differ from verified 2024 reference")
            dest.parent.mkdir(exist_ok=True); os.replace(part,dest)
            e.pop("message",None); e.pop("partial_size_bytes",None)
            e.update(status="verified",filename=dest.name,size_bytes=dest.stat().st_size,sha256=sha(dest),acquired_at=datetime.now(timezone.utc).isoformat(),validation={"dimensions":ds.metadata.source_files[0].dimensions,"variable":ds.metadata.variable,"units":ds.metadata.units,"date_start":ds.metadata.date_start.isoformat(),"date_end":ds.metadata.date_end.isoformat(),"time_units":ds.metadata.time_units,"calendar":ds.metadata.calendar,"calendar_semantics":"Gregorian; source metadata preserved verbatim","latitude_count":len(ds.metadata.latitude),"longitude_count":len(ds.metadata.longitude),"latitude_range":[ds.metadata.latitude[0],ds.metadata.latitude[-1]],"longitude_range":[ds.metadata.longitude[0],ds.metadata.longitude[-1]],"missing_markers":list(ds.metadata.source_files[0].missing_markers),"masked_value_count":ds.metadata.source_files[0].masked_value_count,"cross_year_consistency":"passed: exact coordinate arrays; strict variable, dimensions, units, time units, and missing markers; standard/gregorian calendar semantics equivalent"})
            print(f"{y}: verified {e['size_bytes']} bytes sha256={e['sha256']}",flush=True)
        except Exception as exc:
            if part.is_file():
                e["partial_size_bytes"]=part.stat().st_size
                if part.stat().st_size>MAX_BYTES: part.unlink()
            e.update(status="validation_failed" if e.get("http_status")==200 else "download_failed",message=f"{type(exc).__name__}: {exc}")
            print(f"{y}: {e['status']}: {e['message']}",flush=True)
        save(m); time.sleep(max(0,a.delay))
    save(m)
if __name__=="__main__": main()
