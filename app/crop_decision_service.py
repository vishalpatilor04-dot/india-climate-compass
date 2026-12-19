"""Source-backed, conditional crop guidance; not an operational advisory."""
from __future__ import annotations

from typing import Any

from .rainfall_intelligence import RainfallIntelligenceService


DISTRICTS = {
    "nagpur": {"name": "Nagpur", "lat": 21.1458, "lon": 79.0882},
    "amravati": {"name": "Amravati", "lat": 20.9320, "lon": 77.7523},
    "akola": {"name": "Akola", "lat": 20.7002, "lon": 77.0082},
    "wardha": {"name": "Wardha", "lat": 20.7453, "lon": 78.6022},
    "yavatmal": {"name": "Yavatmal", "lat": 20.3888, "lon": 78.1204},
}

CROPS = {"soybean": "Soybean", "cotton": "Cotton", "chickpea": "Chickpea", "pigeonpea": "Pigeon pea", "wheat": "Wheat"}
STAGES = {"establishment": "Sowing / establishment", "vegetative": "Vegetative", "flowering": "Flowering / reproductive", "maturity": "Maturity / harvest"}

CRIDA_PLAN = "https://icar-crida.res.in/CP-2012/statewiseplans/Maharastra%28Pdf%29/PDKV%2C%20Akola/"
PDKV_DELAY_PLAN = "https://www.pdkv.ac.in/Circulars/cont-planningeng-14.pdf"

# Recommendations are transcribed as conditional actions from district plans.
# Conditions are not inferred from seasonal totals; only source-compatible stages
# and crop labels are matched. No chemical/pesticide recipes are used here.
KNOWLEDGE_BASE: list[dict[str, Any]] = [
    {"districts": ["amravati"], "crops": ["soybean"], "stages": ["establishment"], "condition": "A 15–20 day dry spell after normal onset results in poor emergence or stand.", "action": "If water is available, use protective irrigation. Fill gaps with maize or sesame; consider resowing only if germination is below 50%, after rains return.", "explanation": "The Amravati contingency plan lists these measures for early-season drought after normal onset.", "source": "ICAR-CRIDA, Amravati District Agriculture Contingency Plan", "section": "Section 2.1.1, early-season drought (normal onset), printed p. 16", "url": CRIDA_PLAN + "Amravati.pdf", "limitations": "Plan is an older district contingency document; field stand and water availability must be assessed locally. The dashboard has no sowing/emergence observation."},
    {"districts": ["amravati"], "crops": ["cotton"], "stages": ["establishment"], "condition": "A 15–20 day dry spell after normal onset results in poor establishment.", "action": "Where water is available, use protective irrigation. The plan advises gap filling 7–10 days after sowing when stand is below 80%; avoid fertilizer until soil moisture is sufficient.", "explanation": "These are conditional establishment measures in the Amravati contingency plan.", "source": "ICAR-CRIDA, Amravati District Agriculture Contingency Plan", "section": "Section 2.1.1, early-season drought (normal onset), PDF p. 16", "url": CRIDA_PLAN + "Amravati.pdf", "limitations": "The stand threshold and timing are source-specific; verify current local PDKV/extension advice and field conditions before action."},
    {"districts": ["amravati"], "crops": ["pigeonpea"], "stages": ["establishment"], "condition": "Delayed emergence or poor stand during early-season dry conditions.", "action": "The plan describes gap filling with sesame or maize and protective irrigation where possible.", "explanation": "These measures are listed for pigeonpea under early-season drought in the Amravati plan.", "source": "ICAR-CRIDA, Amravati District Agriculture Contingency Plan", "section": "Section 2.1.1, early-season drought (normal onset), PDF p. 16", "url": CRIDA_PLAN + "Amravati.pdf", "limitations": "The plan does not establish that the selected field has a poor stand or irrigation access."},
    {"districts": ["amravati"], "crops": ["soybean", "cotton", "pigeonpea"], "stages": ["vegetative"], "condition": "A sustained mid-season dry spell; the plan describes a consecutive two-week rainless period.", "action": "The plan recommends intercultivation/weeding to conserve moisture and protective irrigation if possible; it also describes alternate furrows for moisture conservation.", "explanation": "The Amravati plan includes these crop measures for mid-season drought at vegetative stage.", "source": "ICAR-CRIDA, Amravati District Agriculture Contingency Plan", "section": "Section 2.1.1, mid-season drought at vegetative stage, PDF pp. 17–18", "url": CRIDA_PLAN + "Amravati.pdf", "limitations": "A seasonal or monthly rainfall departure cannot establish a two-week field dry spell. No local daily-trigger advisory is generated."},
    {"districts": ["amravati"], "crops": ["soybean", "cotton", "pigeonpea"], "stages": ["flowering"], "condition": "A prolonged dry spell during flowering/fruiting.", "action": "The plan recommends protective irrigation if possible and moisture-conservation measures such as ridges and furrows.", "explanation": "The Amravati plan identifies flowering/fruiting as a contingency stage for these crops under mid-season drought.", "source": "ICAR-CRIDA, Amravati District Agriculture Contingency Plan", "section": "Section 2.1.1, mid-season drought at flowering/fruiting stage, PDF p. 20", "url": CRIDA_PLAN + "Amravati.pdf", "limitations": "No growth-stage, soil type, dry-spell, or irrigation observations are available to determine whether the condition applies."},
    {"districts": ["amravati"], "crops": ["soybean", "cotton", "pigeonpea"], "stages": ["maturity"], "condition": "Early withdrawal of monsoon / terminal drought before crop maturity.", "action": "Where available, the plan advises life-saving supplemental irrigation; it also mentions harvest at physiological maturity where applicable.", "explanation": "This is the plan's terminal-drought contingency for the listed rainfed crops.", "source": "ICAR-CRIDA, Amravati District Agriculture Contingency Plan", "section": "Section 2.1.1, terminal drought, PDF p. 21", "url": CRIDA_PLAN + "Amravati.pdf", "limitations": "The dashboard cannot observe monsoon withdrawal, crop maturity, or available irrigation; this is conditional guidance, not an alert."},
    {"districts": ["amravati"], "crops": ["cotton", "soybean", "pigeonpea"], "stages": ["vegetative", "flowering", "maturity"], "condition": "Continuous high rainfall in a short span causing field waterlogging or surface ponding.", "action": "The plan advises opening field channels to remove excess water and avoid surface ponding; for soybean it also lists drainage and timely harvest/drying when relevant.", "explanation": "These measures appear in the plan's unusual-rain/waterlogging section.", "source": "ICAR-CRIDA, Amravati District Agriculture Contingency Plan", "section": "Section 2.2, continuous high rainfall leading to waterlogging, PDF pp. 23–24", "url": CRIDA_PLAN + "Amravati.pdf", "limitations": "No live rainfall, field ponding, or crop condition is observed. Do not interpret as a current waterlogging warning."},
    {"districts": list(DISTRICTS), "crops": ["soybean", "cotton", "pigeonpea"], "stages": ["establishment"], "condition": "Monsoon onset is delayed by several weeks and contingency crop planning is being considered.", "action": "Consult the PDKV contingency table for the delay interval and district; it lists crop/cropping-system changes for Vidarbha, including soybean–pigeonpea and cotton–pigeonpea options in some intervals.", "explanation": "The PDKV document gives district-group sowing windows and different options for two-, four-, and six-week delays.", "source": "Dr. PDKV, Contingency plans in case of delayed monsoon in Vidarbha region (2014)", "section": "Table: Suggested contingency crops/cropping systems and cultivars, pp. 1–2", "url": PDKV_DELAY_PLAN, "limitations": "Historical 2014 plan; the application has no observed monsoon-onset date or forecast. Not an instruction to switch crops; confirm with current local agricultural extension."},
]


class CropDecisionService:
    def __init__(self, rainfall: RainfallIntelligenceService | None, enso: Any | None, soil_status: dict[str, Any] | None = None):
        self.rainfall = rainfall
        self.enso = enso
        self.soil_status = soil_status or {"available": False, "status": "unavailable_no_verified_source_data"}

    def decide(self, district: str, crop: str, stage: str, year: int) -> dict[str, Any]:
        location = DISTRICTS[district]
        supported_rules = [r for r in KNOWLEDGE_BASE if district in r.get("districts", DISTRICTS) and crop in r["crops"] and stage in r["stages"]]
        rainfall_context: dict[str, Any] = {"available": False, "status": "unavailable", "reason": "Verified IMD archive not mounted"}
        if self.rainfall:
            try:
                rainfall_context = {"available": True, "historical_only": True,
                    "selected_year": year,
                    "anomaly": self.rainfall.anomaly(location["lat"], location["lon"], year, period="jjas"),
                    "trend": self.rainfall.trend(location["lat"], location["lon"], period="jjas", start_year=1991, end_year=2024, rolling_window=5)}
            except Exception as exc:
                rainfall_context = {"available": False, "status": "unavailable", "reason": str(exc)}
        enso_context: dict[str, Any] = {"available": False, "reason": "NOAA CPC index unavailable"}
        if self.enso:
            try:
                indices = self.enso.get_indices()
                latest = indices.get("latest", {}).get("roni")
                enso_context = {"available": bool(latest), "index": "RONI" if latest else None,
                    "latest": latest, "source": indices.get("sources", {}).get("roni"),
                    "note": "Pacific climate context only; not a local crop trigger or forecast."}
            except Exception as exc:
                enso_context = {"available": False, "reason": str(exc)}
        anomaly = (rainfall_context.get("anomaly") or {}).get("departure", {})
        actual_period = (rainfall_context.get("anomaly") or {}).get("actual", {})
        departure_pct = anomaly.get("percentage")
        if not rainfall_context["available"]:
            risk = {"category": "insufficient_information", "label": "Insufficient information", "basis": "No verified historical rainfall result is available."}
        elif not actual_period.get("complete"):
            risk = {"category": "climate_uncertainty", "label": "Climate-related uncertainty", "basis": "The selected JJAS grid-cell rainfall period is incomplete; no seasonal risk band is assigned."}
        elif departure_pct is None:
            risk = {"category": "climate_uncertainty", "label": "Climate-related uncertainty", "basis": "The grid-cell historical departure is incomplete or unavailable."}
        elif departure_pct < -20:
            risk = {"category": "historical_rainfall_deficit_concern", "label": "Historical rainfall deficit concern", "basis": f"Selected {year} JJAS point/grid-cell rainfall was {departure_pct:.1f}% below its application-calculated 1991–2020 same-cell normal; internal descriptive band only."}
        elif departure_pct > 20:
            risk = {"category": "historical_excess_rainfall_concern", "label": "Historical excess-rainfall concern", "basis": f"Selected {year} JJAS point/grid-cell rainfall was {departure_pct:.1f}% above its application-calculated 1991–2020 same-cell normal; internal descriptive band only."}
        else:
            risk = {"category": "historical_within_reference_band", "label": "Historical rainfall within reference band", "basis": f"Selected {year} JJAS point/grid-cell rainfall was within ±20% of its application-calculated 1991–2020 same-cell normal; internal descriptive band only."}
        return {"location": {"district": location["name"], "state": "Maharashtra", "selection_basis": "district reference point; not an area or district average", "latitude": location["lat"], "longitude": location["lon"]},
            "selection": {"crop": crop, "crop_name": CROPS[crop], "growth_stage": stage, "growth_stage_name": STAGES[stage], "historical_rainfall_year": year},
            "risk": {**risk, "operational_warning": False, "official_alert": False},
            "climate": {"rainfall": rainfall_context, "enso": enso_context, "soil_moisture": self.soil_status},
            "recommendations": supported_rules,
            "recommendation_status": "conditional_source_guidance" if supported_rules else "no_applicable_source_rule",
            "confidence": {"type": "source_match_only" if supported_rules else "insufficient_evidence", "basis": "A documented plan matches the selected crop and stage, but no field condition, sowing date, soil type, or irrigation access is observed." if supported_rules else "No sufficiently specific source rule matches the selected crop, stage, and location."},
            "message": "These are source-backed contingency measures for the stated conditions, not real-time advice. Historical rainfall, ENSO status, and unavailable soil moisture do not establish that a field condition is occurring." if supported_rules else "No sufficiently specific source-backed contingency recommendation was found for this crop and growth stage. No action is generated.",
            "limitations": ["Historical rainfall is a nearest 0.25° IMD grid-cell value, not a district average.", "The rainfall normal is application-calculated from 1991–2020 valid years and is not an official IMD normal.", "Historical rainfall is not a weather forecast or current field condition.", "ENSO is regional Pacific context and does not establish local causation.", "Soil moisture is unavailable until a source file is verified.", "No crop stage, soil type, irrigation access, or field condition was observed.", "This is a hackathon demonstration and not an official warning or substitute for local extension advice."]}
