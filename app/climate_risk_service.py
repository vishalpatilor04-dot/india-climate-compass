"""Transparent historical climate context and rainfall sensitivity scenarios."""
from __future__ import annotations

from typing import Any

from .early_warning_service import forecast_availability


class ClimateRiskService:
    def __init__(self, crop_decision: Any, oisst: Any | None = None):
        self.crop_decision = crop_decision
        self.oisst = oisst

    def _sst_diagnostic(self) -> dict[str, Any]:
        source = {"dataset": "NOAA OISST v2.1", "variable": "anom", "units": "°C", "spatial_resolution_degrees": 0.25}
        if self.oisst is None or not hasattr(self.oisst, "list_cached_dates"):
            return {"available": False, "status": "unavailable_no_cached_snapshot", "source": source, "value": None,
                    "reason": "No cached NOAA OISST snapshot is available to this context request; no download was triggered."}
        try:
            dates = self.oisst.list_cached_dates()
            if not dates:
                return {"available": False, "status": "unavailable_no_cached_snapshot", "source": source, "value": None,
                        "reason": "No cached NOAA OISST snapshot is available to this context request; no download was triggered."}
            selected_date = dates[-1]
            diagnostic = self.oisst.lookup_region_mean(selected_date)
            observation = diagnostic.get("observation", {})
            available = observation.get("complete") is True and observation.get("value_c") is not None
            return {"available": available, "status": "cached_diagnostic_available" if available else "cached_diagnostic_incomplete",
                    "source": {**source, "date": observation.get("date", selected_date), "method": diagnostic.get("method"),
                               "region": diagnostic.get("region"), "valid_cell_count": observation.get("valid_cell_count"),
                               "expected_cell_count": observation.get("expected_cell_count"), "valid_cell_fraction": observation.get("valid_cell_fraction")},
                    "value": observation.get("value_c") if available else None,
                    "is_official_enso_index": False,
                    "reason": diagnostic.get("interpretation", "Daily regional SST diagnostic; not RONI or ONI.")}
        except Exception as exc:
            return {"available": False, "status": "unavailable_cache_read_failed", "source": source, "value": None,
                    "reason": f"Cached NOAA OISST diagnostic unavailable: {exc}"}

    def assess(self, district: str, crop: str, stage: str, year: int) -> dict[str, Any]:
        decision = self.crop_decision.decide(district, crop, stage, year)
        climate = decision.get("climate", {})
        rainfall = climate.get("rainfall", {})
        anomaly = rainfall.get("anomaly") or {}
        actual = anomaly.get("actual") or {}
        normal = anomaly.get("normal") or {}
        departure = anomaly.get("departure") or {}
        trend_payload = rainfall.get("trend") or {}
        enso = climate.get("enso", {})
        oisst = self._sst_diagnostic()
        rainfall_available = bool(rainfall.get("available") and actual)
        rainfall_complete = actual.get("complete") is True
        rainfall_status = "complete_historical_observation" if rainfall_complete else ("incomplete_historical_observation" if actual else "unavailable")
        rain_source = anomaly.get("source") or {}
        rainfall_indicator = {
            "available": rainfall_available, "status": rainfall_status,
            "observation_period": {"year": year, "period": anomaly.get("query", {}).get("period", "jjas"), "month": anomaly.get("query", {}).get("month")},
            "actual": actual, "normal": normal, "departure": departure,
            "trend": trend_payload.get("trend"), "grid_cell": anomaly.get("grid_cell"),
            "source": {"dataset": rain_source.get("dataset", "IMD daily gridded rainfall"), "source_url": rain_source.get("source_url"),
                       "units": "mm", "spatial_resolution_degrees": rain_source.get("spatial_resolution_degrees", 0.25),
                       "files": rain_source.get("files", [])},
            "methodology": {"aggregation": anomaly.get("methodology", {}).get("comparison", "sum of daily grid-cell rainfall; no spatial averaging"),
                            "normal": normal.get("method", "application-calculated 1991–2020 normal"),
                            "trend": trend_payload.get("methodology", {}).get("trend", "descriptive complete-year trend; no significance test")},
        }
        risk_items: list[dict[str, Any]] = []
        percentage = departure.get("percentage")
        if not rainfall_available or not rainfall_complete or percentage is None:
            risk_items.append({"category": "insufficient_information", "status": "not_assessed",
                               "title": "Historical rainfall comparison incomplete or unavailable",
                               "explanation": "No complete actual-versus-normal seasonal result is available, so a rainfall concern category is not assigned.",
                               "evidence": rainfall_indicator})
        elif percentage < -20:
            risk_items.append({"category": "historical_rainfall_deficit_concern", "status": "historical_context_only",
                               "title": "Historical rainfall below the application reference band",
                               "explanation": f"Selected {year} JJAS rainfall at the nearest IMD grid cell was {percentage:.1f}% below its application-calculated 1991–2020 normal. This describes the selected past season only.",
                               "evidence": rainfall_indicator})
        elif percentage > 20:
            risk_items.append({"category": "historical_excess_rainfall_concern", "status": "historical_context_only",
                               "title": "Historical rainfall above the application reference band",
                               "explanation": f"Selected {year} JJAS rainfall at the nearest IMD grid cell was {percentage:.1f}% above its application-calculated 1991–2020 normal. This describes the selected past season only.",
                               "evidence": rainfall_indicator})
        else:
            risk_items.append({"category": "historical_within_reference_band", "status": "historical_context_only",
                               "title": "Historical rainfall within the application reference band",
                               "explanation": f"Selected {year} JJAS rainfall at the nearest IMD grid cell was within ±20% of its application-calculated 1991–2020 normal; this is not an official IMD classification.",
                               "evidence": rainfall_indicator})
        latest = enso.get("latest")
        risk_items.append({"category": "enso_related_climate_context", "status": "context_only" if latest else "unavailable",
                           "title": "Regional ENSO context" if latest else "NOAA CPC ENSO context unavailable",
                           "explanation": (f"Latest available {latest.get('index', 'RONI')} for {latest.get('season')} {latest.get('year')} is regional Pacific context; it is not a local crop trigger or forecast." if latest else enso.get("reason", "NOAA CPC index unavailable.")),
                           "evidence": enso})
        recommendations = decision.get("recommendations", [])
        risk_items.append({"category": "crop_stage_vulnerability", "status": "conditional_guidance_only" if recommendations else "not_assessed",
                           "title": "Conditional crop guidance available" if recommendations else "Crop-stage vulnerability not assessed",
                           "explanation": "A matching contingency-plan entry is conditional; available climate summaries do not establish that its field condition is occurring." if recommendations else "No source rule matches this crop, stage and district; field observations and verified crop thresholds are unavailable.",
                           "evidence": recommendations})
        missing = ["current local weather observations", "validated weather forecast", "field dry-spell / ponding observations", "soil type, crop stand and irrigation availability"]
        if not climate.get("soil_moisture", {}).get("available"):
            missing.append("verified soil-moisture measurements")
        if not latest:
            missing.append("latest NOAA CPC RONI observation")
        if not rainfall_complete:
            missing.append("complete selected-period IMD rainfall values")
        forecast = forecast_availability()
        return {
            "location": decision["location"], "selection": decision["selection"],
            "assessment": {"status": "historical_context_only", "risk_score": None,
                           "method": "Separate evidence-led indicators; no combined score, official warning, causal attribution, or forecast."},
            "indicators": {"rainfall": rainfall_indicator, "enso": enso, "sst_diagnostic": oisst,
                           "soil_moisture": climate.get("soil_moisture", {"available": False, "status": "unavailable"}),
                           "forecast": forecast},
            "risk_items": risk_items, "missing_information": missing,
            "crop_guidance": {"status": decision.get("recommendation_status"), "items": recommendations,
                              "message": decision.get("message"), "limitations": decision.get("limitations", [])},
            "official_alert": False,
        }

    def scenario(self, district: str, crop: str, stage: str, year: int, percent_of_baseline: float) -> dict[str, Any]:
        context = self.assess(district, crop, stage, year)
        rainfall = context["indicators"]["rainfall"]
        actual = rainfall.get("actual", {})
        baseline = actual.get("value")
        valid = rainfall.get("available") and actual.get("complete") is True and isinstance(baseline, (int, float))
        if not valid:
            result = {"available": False, "status": "unavailable_or_incomplete_baseline", "baseline_mm": None,
                      "scenario_mm": None, "absolute_change_mm": None, "percentage_change": None,
                      "reason": "A complete verified IMD rainfall period is required before the hypothetical scenario can be calculated."}
        else:
            baseline_value = float(baseline)
            scenario_value = round(baseline_value * float(percent_of_baseline) / 100.0, 1)
            delta = round(scenario_value - baseline_value, 1)
            pct_change = ((scenario_value - baseline_value) / baseline_value * 100.0) if baseline_value != 0 else None
            result = {"available": True, "status": "hypothetical_calculation", "baseline_mm": round(baseline_value, 1),
                      "scenario_mm": scenario_value, "absolute_change_mm": delta,
                      "percentage_change": round(pct_change, 1) if pct_change is not None else None,
                      "percentage_change_unavailable_reason": "Baseline rainfall is zero." if baseline_value == 0 else None,
                      "percent_of_baseline": float(percent_of_baseline), "period": "JJAS", "historical_year": year,
                      "assumptions": ["Selected past JJAS actual at one nearest 0.25° IMD grid cell is the baseline.",
                                      "A uniform arithmetic percentage adjustment is applied to that baseline.",
                                      "The calculation is hypothetical sensitivity analysis, not a forecast or observed value."]}
        return {**context, "scenario": result}
