"""
FastAPI serving application for the House Price Prediction MLOps pipeline.

Endpoints:
  - GET  /              Service discovery metadata and endpoint links
  - GET  /health        Readiness check with active MLflow model metadata (200 / 503)
  - POST /predict       Single-property USD SalePrice prediction
  - GET  /metrics       Prometheus-compatible metrics exposition
  - POST /admin/reload  Token-protected hot-reload from MLflow Model Registry alias
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import math
import os
import secrets
import time
from typing import Any, Dict, List, Optional
import uuid

from fastapi import FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    Info,
    generate_latest,
)

from app.logging_config import configure_logging, request_id_ctx
from app.model_loader import (
    ModelLoadError,
    ModelManager,
    ModelMetadata,
    ModelNotLoadedError,
    PredictionIntegrityError,
)
from app.schemas import (
    ErrorResponse,
    HealthResponse,
    HouseFeaturesRequest,
    PredictionResponse,
    ReloadResponse,
    RootResponse,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prometheus Metrics (default global registry)
# ---------------------------------------------------------------------------
HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total number of HTTP requests processed by the API.",
    labelnames=("method", "endpoint", "status_code"),
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds.",
    labelnames=("method", "endpoint"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
MODEL_PREDICTIONS_TOTAL = Counter(
    "model_predictions_total",
    "Total number of prediction attempts.",
    labelnames=("model_version", "model_alias", "status"),
)
MODEL_PREDICTION_VALUE_USD = Histogram(
    "model_prediction_value_usd",
    "Distribution of predicted house sale prices in USD.",
    buckets=(
        50_000,
        100_000,
        150_000,
        200_000,
        250_000,
        350_000,
        500_000,
        750_000,
        1_000_000,
    ),
)
MODEL_FEATURE_GR_LIV_AREA = Histogram(
    "model_feature_gr_liv_area_sqft",
    "Distribution of incoming GrLivArea (above-grade living area, sq ft).",
    buckets=(500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 4000, 5000),
)
MODEL_FEATURE_TOTAL_BSMT_SF = Histogram(
    "model_feature_total_bsmt_sf",
    "Distribution of incoming TotalBsmtSF (total basement area, sq ft).",
    buckets=(0, 400, 600, 800, 1000, 1200, 1500, 2000, 2500, 3500),
)
MODEL_FEATURE_OVERALL_QUAL = Histogram(
    "model_feature_overall_qual",
    "Distribution of incoming OverallQual ratings (1-10).",
    buckets=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
)
_FEATURE_HISTOGRAMS = (
    ("GrLivArea", MODEL_FEATURE_GR_LIV_AREA),
    ("TotalBsmtSF", MODEL_FEATURE_TOTAL_BSMT_SF),
    ("OverallQual", MODEL_FEATURE_OVERALL_QUAL),
)

MODEL_LOADED_GAUGE = Gauge(
    "model_loaded",
    "Whether an active MLflow Registry model is currently loaded (1=yes, 0=no).",
)
MODEL_INFO = Info(
    "model",
    "Metadata for the currently active MLflow Registry model.",
)
MODEL_RELOAD_TOTAL = Counter(
    "model_reload_total",
    "Total number of /admin/reload calls grouped by outcome.",
    labelnames=("status",),
)

# Quiet endpoints logged at DEBUG so 5s Prometheus scrapes and healthchecks
# do not drown operational INFO logs.
_LOW_NOISE_ENDPOINTS = frozenset({"/health", "/metrics"})


def _sync_model_metrics(manager: ModelManager) -> None:
    """Keep Prometheus model readiness and version gauges aligned with ModelManager."""
    status_info = manager.get_status()
    is_loaded = bool(status_info["model_loaded"])
    MODEL_LOADED_GAUGE.set(1 if is_loaded else 0)
    MODEL_INFO.info(
        {
            "model_name": str(status_info["model_name"]),
            "model_alias": str(status_info["model_alias"]),
            "model_version": str(status_info["model_version"] or "none"),
            "run_id": str(status_info["run_id"] or "none"),
        }
    )


def _observe_key_features(features_dict: Dict[str, Any]) -> Dict[str, float]:
    """Record selected numeric input features in Prometheus histograms safely."""
    observed: Dict[str, float] = {}
    for feature_name, histogram in _FEATURE_HISTOGRAMS:
        raw_val = features_dict.get(feature_name)
        if raw_val is None or isinstance(raw_val, bool):
            continue
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(num_val):
            histogram.observe(num_val)
            observed[feature_name] = num_val
    return observed


def _get_configured_admin_token() -> Optional[str]:
    """Read ADMIN_TOKEN dynamically so runtime env overrides and tests apply cleanly."""
    raw = os.getenv("ADMIN_TOKEN")
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def _get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", str(uuid.uuid4()))


def _build_forbidden_field_hint(field_name: str) -> str:
    """Generate a targeted explanation for common disallowed/unknown input fields."""
    if field_name == "Id":
        return "Remove 'Id': record identifiers must not be submitted as model features."
    if field_name == "SalePrice":
        return (
            "Remove 'SalePrice': the target variable is forbidden in prediction requests."
        )
    return (
        f"Remove or rename '{field_name}': only the 79 documented raw Ames Housing "
        "feature names are accepted."
    )


def _sanitize_validation_errors(errors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert Pydantic error objects into strictly JSON-serializable dicts."""
    sanitized: List[Dict[str, Any]] = []
    for err in errors:
        item: Dict[str, Any] = {
            "type": err.get("type"),
            "loc": [str(part) for part in err.get("loc", ())],
            "msg": err.get("msg"),
        }
        if "input" in err:
            raw_input = err["input"]
            if isinstance(raw_input, (str, int, float, bool)) or raw_input is None:
                item["input"] = raw_input
            else:
                item["input"] = repr(raw_input)
        sanitized.append(item)
    return sanitized


def _error_json_response(
    status_code: int,
    error: str,
    message: str,
    request_id: str,
    forbidden_fields: Optional[List[str]] = None,
    hints: Optional[List[str]] = None,
    details: Optional[List[Dict[str, Any]]] = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=error,
        message=message,
        forbidden_fields=forbidden_fields,
        hints=hints,
        details=details,
        request_id=request_id,
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(exclude_none=True),
        headers={"X-Request-ID": request_id},
    )


def create_app(model_manager: Optional[ModelManager] = None) -> FastAPI:
    """Application factory supporting dependency injection for isolated tests."""
    manager = model_manager or ModelManager()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        app_instance.state.model_manager = manager
        try:
            _, metadata = manager.reload()
            logger.info(
                "Startup model load succeeded",
                extra={
                    "event": "model_startup_loaded",
                    "model_name": metadata.model_name,
                    "model_alias": metadata.model_alias,
                    "model_version": metadata.model_version,
                    "run_id": metadata.run_id,
                },
            )
        except ModelLoadError as exc:
            # Stay alive in degraded state so /health reports 503 and /admin/reload works
            logger.warning(
                "Startup model load failed; API running in degraded state",
                extra={
                    "event": "model_startup_failed",
                    "model_name": manager.model_name,
                    "model_alias": manager.alias,
                    "error": str(exc),
                },
            )
        finally:
            _sync_model_metrics(manager)
        yield

    app_instance = FastAPI(
        title="House Price Prediction API",
        description=(
            "MLflow Model Registry-backed prediction service for Ames Housing "
            "SalePrice estimation (End-to-End MLOps Pipeline)."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app_instance.state.model_manager = manager

    @app_instance.middleware("http")
    async def request_tracking_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        ctx_token = request_id_ctx.set(request_id)
        start_time = time.perf_counter()

        try:
            try:
                response = await call_next(request)
                status_code = response.status_code
            except Exception:
                duration = time.perf_counter() - start_time
                route = request.scope.get("route")
                endpoint = route.path if route else "unmatched"
                HTTP_REQUESTS_TOTAL.labels(
                    method=request.method,
                    endpoint=endpoint,
                    status_code="500",
                ).inc()
                HTTP_REQUEST_DURATION_SECONDS.labels(
                    method=request.method,
                    endpoint=endpoint,
                ).observe(duration)
                logger.exception(
                    "Unhandled exception during HTTP request",
                    extra={
                        "event": "http_unhandled_exception",
                        "method": request.method,
                        "path": request.url.path,
                        "endpoint": endpoint,
                        "status_code": 500,
                        "latency_ms": round(duration * 1000.0, 2),
                    },
                )
                return _error_json_response(
                    status_code=500,
                    error="internal_server_error",
                    message="An unexpected internal error occurred.",
                    request_id=request_id,
                )

            duration = time.perf_counter() - start_time
            route = request.scope.get("route")
            endpoint = route.path if route else "unmatched"

            HTTP_REQUESTS_TOTAL.labels(
                method=request.method,
                endpoint=endpoint,
                status_code=str(status_code),
            ).inc()
            HTTP_REQUEST_DURATION_SECONDS.labels(
                method=request.method,
                endpoint=endpoint,
            ).observe(duration)

            if status_code >= 500:
                log_level = logging.ERROR
            elif status_code >= 400:
                log_level = logging.WARNING
            elif endpoint in _LOW_NOISE_ENDPOINTS:
                log_level = logging.DEBUG
            else:
                log_level = logging.INFO

            logger.log(
                log_level,
                "HTTP request completed",
                extra={
                    "event": "http_request",
                    "method": request.method,
                    "path": request.url.path,
                    "endpoint": endpoint,
                    "status_code": status_code,
                    "latency_ms": round(duration * 1000.0, 2),
                },
            )

            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            request_id_ctx.reset(ctx_token)

    @app_instance.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        raw_errors = exc.errors()
        sanitized_errors = _sanitize_validation_errors(raw_errors)

        forbidden_fields: List[str] = []
        hints: List[str] = []
        for err in sanitized_errors:
            if err.get("type") == "extra_forbidden" and err.get("loc"):
                field_name = err["loc"][-1]
                if field_name not in forbidden_fields:
                    forbidden_fields.append(field_name)
                    hints.append(_build_forbidden_field_hint(field_name))

        if forbidden_fields:
            fields_csv = ", ".join(forbidden_fields)
            message = (
                f"Request rejected due to unknown or forbidden field(s): {fields_csv}."
            )
            error_code = "forbidden_extra_fields"
        else:
            message = "Request payload failed schema validation."
            error_code = "validation_error"

        logger.warning(
            "Request payload rejected by schema validation",
            extra={
                "event": error_code,
                "path": request.url.path,
                "status_code": 422,
                "forbidden_fields": forbidden_fields or None,
                "error_count": len(sanitized_errors),
            },
        )

        return _error_json_response(
            status_code=422,
            error=error_code,
            message=message,
            request_id=_get_request_id(request),
            forbidden_fields=forbidden_fields or None,
            hints=hints or None,
            details=sanitized_errors,
        )

    @app_instance.get(
        "/",
        response_model=RootResponse,
        summary="Service overview and endpoint links",
    )
    def root() -> RootResponse:
        status_info = app_instance.state.model_manager.get_status()
        is_ready = bool(status_info["model_loaded"])
        return RootResponse(
            service="House Price Prediction API",
            version=app_instance.version,
            status="ok" if is_ready else "degraded",
            model_alias=str(status_info["model_alias"]),
            model_version=status_info["model_version"],
            endpoints={
                "docs": "/docs",
                "redoc": "/redoc",
                "health": "/health",
                "predict": "/predict",
                "metrics": "/metrics",
                "admin_reload": "/admin/reload",
            },
        )

    @app_instance.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
        summary="Check API readiness and active MLflow model metadata",
    )
    def health_check(response: Response) -> HealthResponse:
        status_info = app_instance.state.model_manager.get_status()
        is_ready = bool(status_info["model_loaded"])
        response.status_code = 200 if is_ready else 503
        return HealthResponse(
            status="ok" if is_ready else "degraded",
            **status_info,
        )

    @app_instance.post(
        "/predict",
        response_model=PredictionResponse,
        responses={
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        summary="Predict house SalePrice in USD using the active MLflow model alias",
    )
    def predict(
        payload: HouseFeaturesRequest,
        request: Request,
    ) -> PredictionResponse | JSONResponse:
        request_id = _get_request_id(request)
        active_manager: ModelManager = app_instance.state.model_manager
        pred_start = time.perf_counter()

        try:
            features_dict = payload.model_dump(by_alias=True)
            predicted_price, metadata = active_manager.predict(features_dict)
        except ModelNotLoadedError as exc:
            MODEL_PREDICTIONS_TOTAL.labels(
                model_version="none",
                model_alias=active_manager.alias,
                status="model_unavailable",
            ).inc()
            logger.warning(
                "Prediction rejected: no active model loaded",
                extra={
                    "event": "prediction_model_unavailable",
                    "model_name": active_manager.model_name,
                    "model_alias": active_manager.alias,
                    "error": str(exc),
                },
            )
            return _error_json_response(
                status_code=503,
                error="model_unavailable",
                message=str(exc),
                request_id=request_id,
            )
        except PredictionIntegrityError as exc:
            _, meta = active_manager.get_snapshot()
            model_ver = meta.model_version if meta else "none"
            MODEL_PREDICTIONS_TOTAL.labels(
                model_version=model_ver,
                model_alias=active_manager.alias,
                status="integrity_error",
            ).inc()
            logger.error(
                "Prediction integrity check failed",
                extra={
                    "event": "prediction_integrity_error",
                    "model_name": active_manager.model_name,
                    "model_alias": active_manager.alias,
                    "model_version": model_ver,
                    "error": str(exc),
                },
            )
            return _error_json_response(
                status_code=500,
                error="prediction_integrity_error",
                message="Model output failed finiteness or positivity verification.",
                request_id=request_id,
            )
        except Exception:
            _, meta = active_manager.get_snapshot()
            model_ver = meta.model_version if meta else "none"
            MODEL_PREDICTIONS_TOTAL.labels(
                model_version=model_ver,
                model_alias=active_manager.alias,
                status="inference_error",
            ).inc()
            logger.exception(
                "Model inference failed",
                extra={
                    "event": "prediction_inference_error",
                    "model_name": active_manager.model_name,
                    "model_alias": active_manager.alias,
                    "model_version": model_ver,
                },
            )
            return _error_json_response(
                status_code=500,
                error="inference_error",
                message="Model inference failed while processing the request.",
                request_id=request_id,
            )

        meta_typed: ModelMetadata = metadata
        MODEL_PREDICTIONS_TOTAL.labels(
            model_version=meta_typed.model_version,
            model_alias=meta_typed.model_alias,
            status="success",
        ).inc()
        MODEL_PREDICTION_VALUE_USD.observe(predicted_price)
        key_features = _observe_key_features(features_dict)
        inference_latency_ms = round((time.perf_counter() - pred_start) * 1000.0, 2)

        logger.info(
            "Prediction completed",
            extra={
                "event": "prediction_completed",
                "model_name": meta_typed.model_name,
                "model_version": meta_typed.model_version,
                "model_alias": meta_typed.model_alias,
                "run_id": meta_typed.run_id,
                "predicted_sale_price": predicted_price,
                "inference_latency_ms": inference_latency_ms,
                "key_features": key_features,
            },
        )

        return PredictionResponse(
            predicted_sale_price=predicted_price,
            currency="USD",
            model_name=meta_typed.model_name,
            model_version=meta_typed.model_version,
            model_alias=meta_typed.model_alias,
            run_id=meta_typed.run_id,
            request_id=request_id,
        )

    @app_instance.get(
        "/metrics",
        summary="Expose Prometheus metrics",
        include_in_schema=True,
    )
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app_instance.post(
        "/admin/reload",
        response_model=ReloadResponse,
        responses={
            401: {"model": ErrorResponse},
            403: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        summary="Hot-reload the active model from the configured MLflow Registry alias",
    )
    def reload_model(
        request: Request,
        x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token"),
    ) -> ReloadResponse | JSONResponse:
        request_id = _get_request_id(request)
        expected_token = _get_configured_admin_token()

        if expected_token is None:
            MODEL_RELOAD_TOTAL.labels(status="unconfigured").inc()
            logger.error(
                "Reload rejected: ADMIN_TOKEN is not configured",
                extra={
                    "event": "model_reload_unconfigured",
                    "status_code": 503,
                },
            )
            return _error_json_response(
                status_code=503,
                error="admin_token_unconfigured",
                message="ADMIN_TOKEN is not configured on the server; reload endpoint is disabled.",
                request_id=request_id,
            )

        if x_admin_token is None:
            MODEL_RELOAD_TOTAL.labels(status="unauthorized").inc()
            logger.warning(
                "Reload unauthorized: missing X-Admin-Token header",
                extra={
                    "event": "model_reload_unauthorized",
                    "reason": "missing_admin_token",
                    "status_code": 401,
                },
            )
            return _error_json_response(
                status_code=401,
                error="missing_admin_token",
                message="Missing required X-Admin-Token header.",
                request_id=request_id,
            )

        if not secrets.compare_digest(x_admin_token, expected_token):
            MODEL_RELOAD_TOTAL.labels(status="unauthorized").inc()
            logger.warning(
                "Reload unauthorized: invalid X-Admin-Token header",
                extra={
                    "event": "model_reload_unauthorized",
                    "reason": "invalid_admin_token",
                    "status_code": 403,
                },
            )
            return _error_json_response(
                status_code=403,
                error="invalid_admin_token",
                message="Provided X-Admin-Token is invalid.",
                request_id=request_id,
            )

        active_manager: ModelManager = app_instance.state.model_manager
        try:
            previous_version, new_metadata = active_manager.reload()
        except ModelLoadError as exc:
            _sync_model_metrics(active_manager)
            MODEL_RELOAD_TOTAL.labels(status="failure").inc()
            logger.error(
                "Model hot-reload failed",
                extra={
                    "event": "model_reload_failed",
                    "model_name": active_manager.model_name,
                    "model_alias": active_manager.alias,
                    "error": str(exc),
                },
            )
            return _error_json_response(
                status_code=503,
                error="model_reload_failed",
                message=str(exc),
                request_id=request_id,
            )

        _sync_model_metrics(active_manager)
        MODEL_RELOAD_TOTAL.labels(status="success").inc()
        logger.info(
            "Model hot-reload succeeded",
            extra={
                "event": "model_reloaded",
                "previous_version": previous_version,
                "model_name": new_metadata.model_name,
                "model_alias": new_metadata.model_alias,
                "model_version": new_metadata.model_version,
                "run_id": new_metadata.run_id,
                "loaded_at_utc": new_metadata.loaded_at_utc,
            },
        )
        return ReloadResponse(
            status="reloaded",
            previous_version=previous_version,
            model_name=new_metadata.model_name,
            model_alias=new_metadata.model_alias,
            model_version=new_metadata.model_version,
            run_id=new_metadata.run_id,
            loaded_at_utc=new_metadata.loaded_at_utc,
            request_id=request_id,
        )

    return app_instance


configure_logging()
app = create_app()