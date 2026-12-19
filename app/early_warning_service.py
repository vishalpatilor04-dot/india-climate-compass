"""Conservative early-warning envelope. No operational feed is connected yet."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


IMD_FORECAST_REFERENCE = "https://api.imd.gov.in/public/api_reference.html"


def forecast_availability() -> dict[str, Any]:
    """Describe verified integration state without implying live access."""
    return {
        "available": False,
        "status": "unavailable_not_connected",
        "message": "No forecast feed is connected to this application; no outlook or operational warning is available.",
        "sources": [
            {"name": "India Meteorological Department public API", "url": IMD_FORECAST_REFERENCE,
             "documented_products": ["7-day city forecasts", "5-day state/district rainfall forecasts", "district warnings"],
             "application_status": "not_connected", "note": "Portal registration is offered. IMD's 2025 RTI response says API use is free for non-commercial use; applicable API terms and organization access must be confirmed before ingestion."},
            {"name": "ECMWF Open Data", "url": "https://www.ecmwf.int/en/forecasts/datasets/open-data",
             "documented_products": ["IFS and AIFS forecast subset"], "application_status": "not_connected",
             "note": "Published as GRIB2; the open subset is CC BY 4.0 with ECMWF terms and attribution. No files are retrieved or parsed by this application."},
            {"name": "NOAA NCEP GFS", "url": "https://www.nco.ncep.noaa.gov/pmb/products/gfs/",
             "documented_products": ["Global forecast fields, including 0.25-degree products"], "application_status": "not_connected",
             "note": "NOAA states public operational data are openly usable and requests attribution; no GFS data are retrieved or parsed by this application."},
        ],
        "forecast": None,
        "issue_time": None,
        "validity": None,
        "uncertainty": None,
    }


def build_early_warning(district: str, crop: str, stage: str, decision: dict[str, Any]) -> dict[str, Any]:
    """Return a transparent insufficient-data state until current evidence exists.

    Historical rainfall/ENSO context is carried through for inspection only. It
    never activates a watch/advisory or turns source guidance into an alert.
    """
    location = decision["location"]
    selection = decision["selection"]
    climate = decision.get("climate", {})
    missing = ["verified current weather observations", "connected forecast or official warning feed"]
    if not climate.get("rainfall", {}).get("available"):
        missing.append("verified historical rainfall context")
    if not climate.get("enso", {}).get("available"):
        missing.append("latest NOAA CPC ENSO context")
    if not climate.get("soil_moisture", {}).get("available"):
        missing.append("verified soil-moisture measurements")
    alert = {
        "category": "insufficient_data",
        "title": "No current forecast-based warning can be issued",
        "location": location["district"],
        "crop": selection["crop_name"],
        "growth_stage": selection["growth_stage_name"],
        "supporting_evidence": [],
        "reason": "The application has no connected, validated current forecast or operational weather observation feed. Historical summaries cannot establish an active field condition.",
        "recommended_action": "No forecast-triggered action is generated. Consult current IMD bulletins and local agricultural extension guidance for time-sensitive decisions.",
        "source": {"name": "IMD forecast API documentation (candidate source; not connected)", "url": IMD_FORECAST_REFERENCE},
        "data_timestamp": None,
        "limitations": ["This is not an official IMD warning.", "No live forecast or current weather observation was retrieved.", "District reference coordinates and historical grid-cell data are not district-wide or field measurements."],
    }
    return {
        "status": "insufficient_data",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "location": location,
        "selection": selection,
        "forecast": forecast_availability(),
        "alerts": [alert],
        "evidence": {
            "historical_rainfall": climate.get("rainfall", {"available": False, "status": "unavailable"}),
            "enso": climate.get("enso", {"available": False, "status": "unavailable"}),
            "soil_moisture": climate.get("soil_moisture", {"available": False, "status": "unavailable"}),
            "conditional_agricultural_guidance": decision.get("recommendations", []),
        },
        "missing_evidence": missing,
        "evidence_quality": "insufficient_for_current_warning",
        "data_completeness": "No current forecast/observation dataset is connected.",
        "official_alert": False,
        "limitations": decision.get("limitations", []) + alert["limitations"],
    }
