"""FastAPI backend exposing NOAA OISST v2.1 SST and Copernicus ERA5 wind endpoints."""

from __future__ import annotations

import json
import logging
import time
from typing import Literal
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .era5_wind_service import (
    ERA5WindService,
    WindAuthRequiredError,
    WindDateUnavailableError,
    WindInvalidRequestError,
    WindUpstreamError,
)
from .oisst_service import (
    DateNotAvailableError,
    InvalidOISSTRequestError,
    OISSTService,
    UpstreamUnavailableError,
)
from .config import Settings
from .imd_rainfall_archive import ArchiveError, IMDRainfallArchive
from .imd_rainfall_service import RainfallCoordinateError, RainfallDatasetError
from .rainfall_intelligence import RainfallIntelligenceService, RainfallRequestError, RainfallUnavailableError
from .enso_service import EnsoIndexError, NOAAEnsoService
from .crop_decision_service import CROPS, DISTRICTS, STAGES, CropDecisionService
from .early_warning_service import build_early_warning, forecast_availability
from .climate_risk_service import ClimateRiskService
from .irrigation_ai_service import GeminiIrrigationExplainer, IrrigationAIError
from .gemini_farmer_chat import GeminiFarmerChat

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
logger = logging.getLogger("vcc.api")


class IrrigationExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    district: str = Field(min_length=1, max_length=40)
    crop: str = Field(min_length=1, max_length=40)
    stage: str = Field(min_length=1, max_length=40)
    moisture: float = Field(ge=0, le=100)
    trigger: float = Field(ge=0, le=100)
    target: float = Field(ge=0, le=100)
    root_depth_cm: float = Field(gt=0, le=300)


class FarmerChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1500)


class FarmerChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    messages: list[FarmerChatMessage] = Field(min_length=1, max_length=10)
    district: str | None = Field(default=None, max_length=40)
    crop: str | None = Field(default=None, max_length=40)
    stage: str | None = Field(default=None, max_length=40)
    moisture: float | None = Field(default=None, ge=0, le=100)
    trigger: float | None = Field(default=None, ge=0, le=100)
    target: float | None = Field(default=None, ge=0, le=100)
    root_depth_cm: float | None = Field(default=None, gt=0, le=300)


def _configure_logging() -> None:
    class JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            payload = {
                "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }
            for key in ("event", "method", "path", "status_code", "duration_ms", "dataset", "date", "cache", "error"):
                if hasattr(record, key):
                    payload[key] = getattr(record, key)
            if record.exc_info:
                payload["exception"] = self.formatException(record.exc_info)
            return json.dumps(payload, ensure_ascii=False, default=str)

    root = logging.getLogger()
    if not any(getattr(handler, "_vcc_json_handler", False) for handler in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        handler._vcc_json_handler = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(logging.INFO)


def create_app(
    service: OISSTService | None = None,
    cache_dir: Path | None = None,
    wind_service: ERA5WindService | None = None,
    settings: Settings | None = None,
    rainfall_service: RainfallIntelligenceService | None = None,
    enso_service: NOAAEnsoService | None = None,
) -> FastAPI:
    _configure_logging()
    cfg = settings or Settings.from_environment()
    base_cache = cache_dir or cfg.cache_dir or DEFAULT_CACHE_DIR
    svc = service or OISSTService(base_cache, timeout_seconds=cfg.upstream_timeout_seconds)
    wind_svc = wind_service or ERA5WindService(base_cache, upstream_timeout_seconds=cfg.upstream_timeout_seconds)
    enso_svc = enso_service or NOAAEnsoService(base_cache, timeout_seconds=cfg.upstream_timeout_seconds)
    archive_root = Path(__file__).resolve().parent.parent / "data" / "rainfall" / "imd_025"
    rainfall_svc = rainfall_service
    if rainfall_svc is None:
        try:
            candidate_rainfall_svc = RainfallIntelligenceService(IMDRainfallArchive(archive_root))
            if candidate_rainfall_svc.archive.available_verified_years:
                rainfall_svc = candidate_rainfall_svc
        except ArchiveError:
            # Keep the rest of the API available on hosts where raw archive data
            # has not been mounted. Rainfall routes return an explicit 503.
            rainfall_svc = None
    crop_decision_svc = CropDecisionService(rainfall_svc, enso_svc, {
        "available": False,
        "status": "unavailable_no_verified_source_data",
        "message": "No verified soil-moisture measurements are available; soil moisture is not used as a decision input.",
    })
    climate_risk_svc = ClimateRiskService(crop_decision_svc, svc)
    irrigation_ai = GeminiIrrigationExplainer(cfg.gemini_api_key, cfg.gemini_model, cfg.upstream_timeout_seconds)
    farmer_chat_ai = GeminiFarmerChat(cfg.gemini_api_key, cfg.gemini_model, cfg.upstream_timeout_seconds)

    app = FastAPI(
        title="India Climate Compass — Scientific Climate Data API",
        version="0.3.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.allowed_cors_origins),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-OISST-Date", "X-OISST-Status", "X-OISST-Baseline", "X-OISST-Variable", "X-OISST-Data-Kind"],
    )

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        except Exception:
            logger.exception("Unhandled request error", extra={"event": "request_error", "method": request.method, "path": request.url.path})
            raise
        finally:
            logger.info("HTTP request", extra={"event": "http_request", "method": request.method, "path": request.url.path, "status_code": status_code, "duration_ms": round((time.perf_counter() - started) * 1000, 2)})

    @app.exception_handler(Exception)
    async def internal_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled application error", extra={"event": "internal_error", "method": request.method, "path": request.url.path})
        return JSONResponse(status_code=500, content={"detail": "Internal server error", "code": "internal_error"})

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            code = "data_not_available" if request.scope.get("route") else "not_implemented"
        else:
            code = {401: "credentials_required", 422: "invalid_request", 502: "upstream_unavailable"}.get(exc.status_code, "request_failed")
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail, "code": code}, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def request_validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        logger.info("Request validation failed", extra={"event": "data_validation_failure", "method": request.method, "path": request.url.path})
        return JSONResponse(status_code=422, content={"detail": exc.errors(), "code": "invalid_request"})

    @app.get("/api/v1/health")
    def health() -> dict[str, object]:
        ok_auth, _ = wind_svc.has_cds_credentials()
        wind_cached = bool(wind_svc.list_retrieved_timestamps("10m"))
        return {
            "ok": True,
            "service": "vcc-climate-backend",
            "environment": cfg.app_environment,
            "datasets": ["NOAA OISST v2.1", "Copernicus ERA5"],
            "era5_auth_configured": ok_auth,
            "capabilities": {
                "noaa_oisst": {"implemented": True, "data_kind": "daily_sst_anomaly", "absolute_sst": False},
                "era5_10m_wind": {
                    "implemented": True,
                    "available": wind_cached,
                    "retrieval_configured": ok_auth,
                    "status": "cached_data_available" if wind_cached else ("credentials_configured_no_cached_data" if ok_auth else "unavailable_missing_credentials_and_cached_data"),
                },
                "geography": {"implemented": False, "status": "not_implemented"},
                "rainfall": {
                    "implemented": bool(rainfall_svc and rainfall_svc.archive.available_verified_years),
                    "status": "verified_archive_available" if rainfall_svc and rainfall_svc.archive.available_verified_years else "unavailable_archive_not_mounted",
                    "verified_years": list(rainfall_svc.archive.available_verified_years) if rainfall_svc is not None else [],
                },
                "temperature_history": {"implemented": False, "status": "not_implemented"},
                "forecasts": {"implemented": True, "available": False, "status": "status_only_no_feed_connected"},
                "early_warning": {"implemented": True, "available": False, "status": "insufficient_data_until_current_feed_connected", "official_alerts": False},
                "climate_risk_context": {"implemented": True, "status": "separate_historical_indicators_no_combined_score"},
                "rainfall_scenario": {"implemented": True, "requires": "complete_verified_IMD_JJAS_grid_cell_period", "forecast": False},
                "crop_suitability": {"implemented": False, "status": "not_implemented", "note": "No crop suitability scores or agronomic thresholds are provided."},
                "crop_decision_support": {"implemented": True, "status": "source_backed_conditional_guidance", "supported_districts": sorted(DISTRICTS), "supported_crops": sorted(CROPS), "supported_stages": sorted(STAGES)},
                "gemini_irrigation_explainer": {"implemented": True, "available": bool(cfg.gemini_api_key), "status": "configured" if cfg.gemini_api_key else "unavailable_missing_api_key", "model": cfg.gemini_model},
                "gemini_farmer_chat": {"implemented": True, "available": bool(cfg.gemini_api_key), "status": "configured" if cfg.gemini_api_key else "unavailable_missing_api_key", "model": cfg.gemini_model, "languages": "automatic multilingual replies"},
                "enso_index": {"implemented": True, "status": "noaa_cpc_live_with_verified_cache_fallback"},
                "nino34_oisst": {"implemented": True, "status": "daily_region_mean_minimum_90_percent_coverage"},
                "soil_moisture": {
                    "implemented": False,
                    "available": False,
                    "status": "unavailable_no_verified_source_data",
                    "message": "No inspected SMAP, ERA5-Land, or MOSDAC soil-moisture sample is mounted; no point values or indicators are served.",
                    "candidates": ["NASA SMAP L4 SPL4SMGP", "Copernicus ERA5-Land", "ISRO MOSDAC Soil Wetness Index"],
                },
                "postgis": {"implemented": False, "status": "not_connected"},
            },
        }

    @app.get("/api/climate/sst/metadata")
    def sst_metadata() -> dict[str, object]:
        return svc.get_metadata_payload()

    @app.get("/api/climate/sst/dates")
    def sst_dates() -> dict[str, object]:
        catalog = svc.get_available_dates_catalog()
        if not catalog.get("upstream_reachable") and not catalog.get("cached_dates"):
            raise HTTPException(
                status_code=503,
                detail=f"NOAA archive unreachable and no dates cached locally ({catalog.get('upstream_error') or 'network error'}).",
            )
        return catalog

    @app.get("/api/climate/sst/layer")
    def sst_layer(
        date: str = Query(..., description="Observation date in YYYY-MM-DD format"),
    ) -> Response:
        try:
            png_bytes, provenance = svc.get_layer_png(date)
        except InvalidOISSTRequestError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except DateNotAvailableError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except UpstreamUnavailableError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        status = str(provenance.get("status", "unknown"))
        canon = str(provenance.get("date", date))
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-OISST-Date": canon,
                "X-OISST-Status": status,
                "X-OISST-Baseline": "1971-2000",
                "Cache-Control": "public, max-age=3600",
            },
        )

    @app.get("/api/climate/sst/value")
    def sst_value(
        lat: float = Query(..., ge=-90.0, le=90.0, description="Latitude in degrees North (-90..90)"),
        lon: float = Query(..., ge=-360.0, le=360.0, description="Longitude in degrees East (-180..180 or 0..360)"),
        date: str = Query(..., description="Observation date in YYYY-MM-DD format"),
    ) -> dict[str, object]:
        try:
            return svc.lookup_value(lat=lat, lon=lon, date_str=date)
        except InvalidOISSTRequestError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except DateNotAvailableError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except UpstreamUnavailableError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/climate/enso/indices")
    def enso_indices() -> dict[str, object]:
        try:
            return enso_svc.get_indices()
        except EnsoIndexError as exc:
            raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "300"}) from exc

    @app.get("/api/climate/enso/nino34")
    def enso_nino34(
        date: str = Query(..., description="NOAA OISST observation date, YYYY-MM-DD"),
        comparison_date: str | None = Query(None, description="Optional OISST observation comparison date"),
    ) -> dict[str, object]:
        try:
            OISSTService.validate_date_str(date)
            if comparison_date is not None:
                OISSTService.validate_date_str(comparison_date)
            return svc.lookup_region_mean(date, comparison_date)
        except InvalidOISSTRequestError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except DateNotAvailableError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except UpstreamUnavailableError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/climate/enso/monsoon")
    def enso_monsoon() -> dict[str, object]:
        if rainfall_svc is None:
            raise HTTPException(status_code=503, detail="Verified IMD rainfall archive is not mounted", headers={"Retry-After": "300"})
        try:
            indices = enso_svc.get_indices()
            if not indices["sources"].get("roni", {}).get("available"):
                raise EnsoIndexError("NOAA CPC RONI is unavailable")
            return rainfall_svc.enso_jjas_relationship(indices["indices"]["roni"])
        except EnsoIndexError as exc:
            raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "300"}) from exc
        except RainfallUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "300"}) from exc

    @app.get("/api/climate/wind/metadata")
    def wind_metadata() -> dict[str, object]:
        return wind_svc.get_metadata_payload()

    @app.get("/api/climate/wind/dates")
    def wind_dates() -> dict[str, object]:
        return wind_svc.get_dates_payload()

    @app.get("/api/climate/wind/grid")
    def wind_grid(
        date: str = Query(..., description="UTC date in YYYY-MM-DD format"),
        hour: int = Query(12, ge=0, le=23, description="UTC hour (0..23)"),
        level: str = Query("10m", description="Atmospheric level ('10m'; future: '850hPa', '250hPa')"),
    ) -> dict[str, object]:
        try:
            return wind_svc.get_grid_payload(date_str=date, hour=hour, level=level)
        except WindAuthRequiredError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except WindInvalidRequestError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except WindDateUnavailableError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except WindUpstreamError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/climate/wind/value")
    def wind_value(
        lat: float = Query(..., ge=-90.0, le=90.0, description="Latitude (-90..90)"),
        lon: float = Query(..., ge=-360.0, le=360.0, description="Longitude (-180..180 or 0..360)"),
        date: str = Query(..., description="UTC date in YYYY-MM-DD format"),
        hour: int = Query(12, ge=0, le=23, description="UTC hour (0..23)"),
        level: str = Query("10m", description="Atmospheric level"),
    ) -> dict[str, object]:
        try:
            return wind_svc.lookup_value(lat=lat, lon=lon, date_str=date, hour=hour, level=level)
        except WindAuthRequiredError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except WindInvalidRequestError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except WindDateUnavailableError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except WindUpstreamError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    def rainfall_call(operation):
        if rainfall_svc is None:
            raise HTTPException(status_code=503, detail="Verified rainfall archive is not mounted", headers={"Retry-After": "300"})
        try:
            return operation()
        except RainfallRequestError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RainfallCoordinateError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (RainfallUnavailableError, ArchiveError, RainfallDatasetError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/climate/rainfall/daily")
    def rainfall_daily(
        lat: float = Query(..., ge=-90, le=90),
        lon: float = Query(..., ge=-180, le=360),
        date: str = Query(..., description="IMD date YYYY-MM-DD"),
    ) -> dict[str, object]:
        return rainfall_call(lambda: rainfall_svc.daily(lat, lon, date))

    @app.get("/api/climate/rainfall/period")
    def rainfall_period(
        lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=360),
        year: int = Query(..., ge=1991, le=2024),
        period: Literal["monthly", "jjas", "annual"] = Query(...),
        month: int | None = Query(None, ge=1, le=12),
        statistic: Literal["total", "mean_daily"] = Query("total"),
    ) -> dict[str, object]:
        return rainfall_call(lambda: rainfall_svc.historical(lat, lon, year, period=period, month=month, statistic=statistic))

    @app.get("/api/climate/rainfall/normals")
    def rainfall_normals(
        lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=360),
        period: Literal["monthly", "jjas", "annual"] = Query(...), month: int | None = Query(None, ge=1, le=12),
    ) -> dict[str, object]:
        return rainfall_call(lambda: rainfall_svc.normal(lat, lon, period=period, month=month))

    @app.get("/api/climate/rainfall/anomaly")
    def rainfall_anomaly(
        lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=360),
        year: int = Query(..., ge=1991, le=2024), period: Literal["monthly", "jjas", "annual"] = Query(...),
        month: int | None = Query(None, ge=1, le=12),
    ) -> dict[str, object]:
        return rainfall_call(lambda: rainfall_svc.anomaly(lat, lon, year, period=period, month=month))

    @app.get("/api/climate/rainfall/compare")
    def rainfall_compare(
        lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=360),
        year: int = Query(..., ge=1991, le=2024), comparison_year: int = Query(..., ge=1991, le=2024),
        period: Literal["monthly", "jjas", "annual"] = Query(...), month: int | None = Query(None, ge=1, le=12),
    ) -> dict[str, object]:
        return rainfall_call(lambda: rainfall_svc.compare(lat, lon, year, comparison_year, period=period, month=month))

    @app.get("/api/climate/rainfall/trend")
    def rainfall_trend(
        lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=360),
        period: Literal["monthly", "jjas", "annual"] = Query(...), month: int | None = Query(None, ge=1, le=12),
        start_year: int = Query(1991, ge=1991, le=2024), end_year: int = Query(2024, ge=1991, le=2024),
        rolling_window: int = Query(5, ge=2, le=34),
    ) -> dict[str, object]:
        return rainfall_call(lambda: rainfall_svc.trend(lat, lon, period=period, month=month, start_year=start_year, end_year=end_year, rolling_window=rolling_window))

    @app.get("/api/climate/rainfall/risk")
    def rainfall_risk(
        lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=360),
        year: int = Query(..., ge=1991, le=2024), period: Literal["monthly", "jjas", "annual"] = Query(...),
        month: int | None = Query(None, ge=1, le=12),
    ) -> dict[str, object]:
        return rainfall_call(lambda: rainfall_svc.risk(lat, lon, year, period=period, month=month))

    @app.get("/api/v1/crops/decision")
    def crop_decision(
        district: str = Query(..., description="Supported Maharashtra district key"),
        crop: str = Query(..., description="Supported crop key"),
        stage: str = Query(..., description="Selected crop growth stage key"),
        year: int = Query(2024, ge=1991, le=2024, description="Historical IMD JJAS year; never a forecast"),
    ) -> dict[str, object]:
        if district not in DISTRICTS:
            raise HTTPException(status_code=422, detail=f"Unsupported district. Choose one of: {', '.join(sorted(DISTRICTS))}")
        if crop not in CROPS:
            raise HTTPException(status_code=422, detail=f"Unsupported crop. Choose one of: {', '.join(sorted(CROPS))}")
        if stage not in STAGES:
            raise HTTPException(status_code=422, detail=f"Unsupported growth stage. Choose one of: {', '.join(sorted(STAGES))}")
        return crop_decision_svc.decide(district, crop, stage, year)

    @app.post("/api/v1/irrigation/explain")
    async def explain_irrigation(payload: IrrigationExplainRequest = Body(...)) -> dict[str, object]:
        if payload.district not in DISTRICTS:
            raise HTTPException(status_code=422, detail="Choose a supported Vidarbha area.")
        if payload.crop not in CROPS:
            raise HTTPException(status_code=422, detail="Choose a crop shown in the app.")
        if payload.stage not in STAGES:
            raise HTTPException(status_code=422, detail="Choose a crop stage shown in the app.")
        if payload.target <= payload.trigger:
            raise HTTPException(status_code=422, detail="The target level must be higher than the watering trigger.")
        try:
            return await irrigation_ai.explain(
                district=payload.district, crop=payload.crop, stage=payload.stage,
                moisture=payload.moisture, trigger=payload.trigger,
                target=payload.target, root_depth_cm=payload.root_depth_cm,
            )
        except IrrigationAIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.post("/api/v1/farmer-chat")
    async def farmer_chat(payload: FarmerChatRequest = Body(...)) -> dict[str, object]:
        if not cfg.gemini_api_key:
            raise HTTPException(status_code=503, detail="The Farm Helper is not set up yet. Add a Gemini API key to the backend.")
        if payload.messages[-1].role != "user":
            raise HTTPException(status_code=422, detail="Send a question to continue the chat.")
        if payload.district is not None and payload.district not in DISTRICTS:
            raise HTTPException(status_code=422, detail=f"Local rainfall and crop records are currently available for: {', '.join(sorted(DISTRICTS))}.")
        if payload.crop is not None and payload.crop not in CROPS:
            raise HTTPException(status_code=422, detail="Choose a crop shown in the app.")
        if payload.stage is not None and payload.stage not in STAGES:
            raise HTTPException(status_code=422, detail="Choose a crop stage shown in the app.")

        local_context: dict[str, object] = {
            "selected_area": DISTRICTS[payload.district]["name"] if payload.district else None,
            "selected_crop": CROPS.get(payload.crop) if payload.crop else None,
            "selected_crop_stage": STAGES.get(payload.stage) if payload.stage else None,
            "local_coverage_note": "Verified rainfall points and source-backed crop rules are available only for selected Vidarbha districts. A reference point is not a district average or the farmer's exact field.",
            "forecasts": {"available": False, "note": "No live forecast feed is connected."},
            "soil_moisture_sensor": {"available": False, "note": "No verified sensor or soil-moisture feed is connected."},
        }
        source_cards: list[dict[str, str]] = []
        if rainfall_svc is not None and payload.district:
            point = DISTRICTS[payload.district]
            years = list(rainfall_svc.archive.available_verified_years)
            if years:
                latest_year = max(years)
                try:
                    rainfall = rainfall_svc.anomaly(point["lat"], point["lon"], latest_year, period="jjas")
                    normal = rainfall_svc.normal(point["lat"], point["lon"], period="jjas")
                    trend = rainfall_svc.trend(point["lat"], point["lon"], period="jjas", start_year=min(years), end_year=max(years), rolling_window=5)
                    local_context["rainfall_history"] = {
                        "source": "India Meteorological Department daily gridded rainfall",
                        "period": "June–September (JJAS)",
                        "latest_complete_or_available_year": latest_year,
                        "selected_year_actual": rainfall.get("actual"),
                        "application_calculated_1991_2020_normal": normal.get("normal"),
                        "departure_from_normal": rainfall.get("departure"),
                        "trend_summary": {key: trend.get("trend", {}).get(key) for key in ("slope_mm_per_year", "r_squared", "valid_year_count")},
                        "yearly_values_mm": trend.get("trend", {}).get("annual_values", []),
                        "limits": "Nearest 0.25-degree grid cell; historical only; normal calculated by this app; no area average or live forecast.",
                    }
                    source_cards.append({"name": "IMD daily gridded rainfall archive", "detail": f"JJAS records at the nearest reference grid cell, {min(years)}–{max(years)}"})
                except Exception:
                    local_context["rainfall_history"] = {"available": False, "note": "Historical rainfall could not be retrieved for this request."}

        if payload.district and payload.crop and payload.stage and payload.district in DISTRICTS:
            decision = crop_decision_svc.decide(payload.district, payload.crop, payload.stage, max(rainfall_svc.archive.available_verified_years) if rainfall_svc and rainfall_svc.archive.available_verified_years else 2024)
            local_context["conditional_crop_guidance"] = {
                "status": decision.get("recommendation_status"),
                "rules": decision.get("recommendations", []),
                "message": decision.get("message"),
                "limits": decision.get("limitations", []),
            }
            for recommendation in decision.get("recommendations", []):
                card = {"name": str(recommendation.get("source", "Agriculture source")), "detail": str(recommendation.get("section", "Conditional crop guidance"))}
                if recommendation.get("url"):
                    card["url"] = str(recommendation["url"])
                if card not in source_cards:
                    source_cards.append(card)
            enso = decision.get("climate", {}).get("enso", {})
            if enso.get("available") and enso.get("source"):
                source_cards.append({"name": "NOAA Climate Prediction Center", "detail": "ENSO index; regional Pacific context only"})
                local_context["enso_context"] = {key: enso.get(key) for key in ("available", "index", "latest", "note")}
            else:
                local_context["enso_context"] = {"available": False, "note": "ENSO index not available for this response."}

        if any(value is not None for value in (payload.moisture, payload.trigger, payload.target, payload.root_depth_cm)):
            local_context["farmer_entered_irrigation_inputs"] = {
                "soil_reading_percent": payload.moisture,
                "watering_trigger_percent": payload.trigger,
                "target_percent": payload.target,
                "root_depth_cm": payload.root_depth_cm,
                "note": "These are values typed by the farmer, not verified sensor measurements. The app does not infer a current field condition from them.",
            }

        try:
            answer = await farmer_chat_ai.reply(
                [message.model_dump() for message in payload.messages], local_context,
            )
        except IrrigationAIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        return {"answer": answer, "sources": source_cards[:5], "context_status": "verified_local_records_attached" if local_context.get("rainfall_history", {}).get("selected_year_actual") else "local_records_unavailable_for_selection"}

    @app.get("/api/v1/forecasts/status")
    def forecasts_status() -> dict[str, object]:
        return forecast_availability()

    @app.get("/api/v1/early-warning")
    def early_warning(
        district: str = Query(..., description="Supported Maharashtra district key"),
        crop: str = Query(..., description="Supported crop key"),
        stage: str = Query(..., description="Selected crop growth stage key"),
        year: int = Query(2024, ge=1991, le=2024, description="Historical IMD context year; never a forecast"),
    ) -> dict[str, object]:
        if district not in DISTRICTS:
            raise HTTPException(status_code=422, detail=f"Unsupported district. Choose one of: {', '.join(sorted(DISTRICTS))}")
        if crop not in CROPS:
            raise HTTPException(status_code=422, detail=f"Unsupported crop. Choose one of: {', '.join(sorted(CROPS))}")
        if stage not in STAGES:
            raise HTTPException(status_code=422, detail=f"Unsupported growth stage. Choose one of: {', '.join(sorted(STAGES))}")
        context = crop_decision_svc.decide(district, crop, stage, year)
        return build_early_warning(district, crop, stage, context)

    def validate_risk_selection(district: str, crop: str, stage: str) -> None:
        if district not in DISTRICTS:
            raise HTTPException(status_code=422, detail=f"Unsupported district. Choose one of: {', '.join(sorted(DISTRICTS))}")
        if crop not in CROPS:
            raise HTTPException(status_code=422, detail=f"Unsupported crop. Choose one of: {', '.join(sorted(CROPS))}")
        if stage not in STAGES:
            raise HTTPException(status_code=422, detail=f"Unsupported growth stage. Choose one of: {', '.join(sorted(STAGES))}")

    @app.get("/api/v1/climate-risk/context")
    def climate_risk_context(
        district: str = Query(...), crop: str = Query(...), stage: str = Query(...),
        year: int = Query(2024, ge=1991, le=2024),
    ) -> dict[str, object]:
        validate_risk_selection(district, crop, stage)
        return climate_risk_svc.assess(district, crop, stage, year)

    @app.get("/api/v1/climate-risk/scenario")
    def climate_risk_scenario(
        district: str = Query(...), crop: str = Query(...), stage: str = Query(...),
        year: int = Query(2024, ge=1991, le=2024),
        percent_of_baseline: float = Query(100, ge=0, le=200, description="Hypothetical percentage of the complete historical JJAS baseline"),
    ) -> dict[str, object]:
        validate_risk_selection(district, crop, stage)
        return climate_risk_svc.scenario(district, crop, stage, year, percent_of_baseline)

    return app


app = create_app()
