"""
Thread-safe MLflow Model Registry loader and inference wrapper.

Resolves the active serving model dynamically via the configured registry alias
(default: MODEL_ALIAS=champion on house-price-lasso) and supports atomic
hot-reloading while preserving the last known good model on failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
import threading
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd

from src.config import ALL_RAW_FEATURES, MLFLOW_CONFIG

logger = logging.getLogger(__name__)

# Exact 35 numeric/temporal/cyclical columns in the 79-feature Ames schema
NUMERIC_TEMPORAL_COLUMNS: Tuple[str, ...] = (
    # Continuous / discrete numeric (30)
    "LotFrontage",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageCars",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
    # Temporal calendar years (4)
    "YearBuilt",
    "YearRemodAdd",
    "GarageYrBlt",
    "YrSold",
    # Cyclical calendar month (1)
    "MoSold",
)


class ModelLoadError(RuntimeError):
    """Raised when resolving or loading a model from MLflow Model Registry fails."""


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested while no active model is loaded."""


class PredictionIntegrityError(RuntimeError):
    """Raised when model output violates finiteness or positivity (> $0) rules."""


@dataclass(frozen=True)
class ModelMetadata:
    """Immutable metadata snapshot describing the currently loaded model."""

    model_name: str
    model_alias: str
    model_version: str
    run_id: str
    quality_gate_status: Optional[str]
    loaded_at_utc: str
    promoted_at_utc: Optional[str] = None
    rolled_back_at_utc: Optional[str] = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def redact_tracking_uri(uri: str) -> str:
    """Strip any embedded credentials from a tracking URI before exposing it via API."""
    try:
        parsed = urlsplit(uri)
        if parsed.password is None and parsed.username is None:
            return uri
        host = parsed.hostname or ""
        if parsed.port is not None:
            host = f"{host}:{parsed.port}"
        netloc = f"***@{host}" if host else "***"
        return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    except ValueError:
        return "<redacted>"


def _normalize_ms_subclass(value: Any) -> Any:
    """
    Normalize MSSubClass to a clean integer string (e.g., 60 or '60.0' -> '60')
    so DomainSemanticImputer matches the training OneHotEncoder vocabulary.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return np.nan
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    if not text:
        return np.nan
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def prepare_input_dataframe(features: Dict[str, Any]) -> pd.DataFrame:
    """
    Align a single request payload dict to the exact 79-column ALL_RAW_FEATURES
    schema and cast numeric/temporal columns to float64 so NaNs pass cleanly.
    """
    numeric_set = set(NUMERIC_TEMPORAL_COLUMNS)
    row: Dict[str, Any] = {}

    for col in ALL_RAW_FEATURES:
        val = features.get(col, None)
        if col == "MSSubClass":
            row[col] = _normalize_ms_subclass(val)
        elif col in numeric_set:
            row[col] = np.nan if val is None else float(val)
        else:
            row[col] = np.nan if val is None else str(val)

    df = pd.DataFrame([row], columns=list(ALL_RAW_FEATURES))
    for col in NUMERIC_TEMPORAL_COLUMNS:
        df[col] = df[col].astype("float64")
    return df


class ModelManager:
    """Manages active MLflow-backed sklearn pipeline with atomic reload semantics."""

    def __init__(
        self,
        tracking_uri: Optional[str] = None,
        model_name: Optional[str] = None,
        alias: Optional[str] = None,
        loader_fn: Optional[Callable[[str], Any]] = None,
        client_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.tracking_uri: str = tracking_uri or str(MLFLOW_CONFIG["tracking_uri"])
        self.model_name: str = model_name or str(MLFLOW_CONFIG["registered_model_name"])
        self.alias: str = alias or str(MLFLOW_CONFIG["default_serving_alias"])
        self._loader_fn = loader_fn or mlflow.sklearn.load_model
        self._client_factory = client_factory or (
            lambda uri: MlflowClient(tracking_uri=uri)
        )

        self._lock = threading.RLock()
        self._model: Any = None
        self._metadata: Optional[ModelMetadata] = None
        self._last_error: Optional[str] = None
        self._last_error_at_utc: Optional[str] = None

    def _fetch_from_registry(self) -> Tuple[Any, ModelMetadata]:
        """Resolve alias -> exact version, load artifact, and validate predict() interface."""
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            client = self._client_factory(self.tracking_uri)
            mv = client.get_model_version_by_alias(name=self.model_name, alias=self.alias)

            version = str(mv.version)
            run_id = str(mv.run_id)
            tags = dict(mv.tags or {})

            # Load by the exact resolved version URI to guarantee metadata/weight atomicity
            version_uri = f"models:/{self.model_name}/{version}"
            model = self._loader_fn(version_uri)

            if not callable(getattr(model, "predict", None)):
                raise ModelLoadError(
                    f"Loaded artifact at '{version_uri}' does not expose a callable predict()."
                )

            metadata = ModelMetadata(
                model_name=self.model_name,
                model_alias=self.alias,
                model_version=version,
                run_id=run_id,
                quality_gate_status=tags.get("quality_gate_status"),
                loaded_at_utc=_utc_now_iso(),
                promoted_at_utc=tags.get("promoted_at_utc"),
                rolled_back_at_utc=tags.get("rolled_back_at_utc"),
            )
            return model, metadata
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load '{self.model_name}@{self.alias}' from MLflow Registry: {exc}"
            ) from exc

    def reload(self) -> Tuple[Optional[str], ModelMetadata]:
        """
        Atomically load the latest version pointed to by ``self.alias``.
        Preserves the last known good model if fetching or loading fails.
        """
        with self._lock:
            previous_version = self._metadata.model_version if self._metadata else None
            try:
                new_model, new_metadata = self._fetch_from_registry()
            except ModelLoadError as exc:
                self._last_error = str(exc)
                self._last_error_at_utc = _utc_now_iso()
                logger.error(
                    "Model reload failed; preserving active version=%s. Error: %s",
                    previous_version,
                    exc,
                )
                raise

            self._model = new_model
            self._metadata = new_metadata
            self._last_error = None
            self._last_error_at_utc = None

            logger.info(
                "Loaded model %s@%s -> v%s (run_id=%s, previous=%s)",
                new_metadata.model_name,
                new_metadata.model_alias,
                new_metadata.model_version,
                new_metadata.run_id,
                previous_version,
            )
            return previous_version, new_metadata

    def get_snapshot(self) -> Tuple[Any, Optional[ModelMetadata]]:
        """Return a consistent (model, metadata) pair atomically."""
        with self._lock:
            return self._model, self._metadata

    def get_status(self) -> Dict[str, Any]:
        """Return current readiness, metadata, and last error state for /health."""
        with self._lock:
            meta = self._metadata
            return {
                "model_loaded": self._model is not None and meta is not None,
                "model_name": self.model_name,
                "model_alias": self.alias,
                "model_version": meta.model_version if meta else None,
                "run_id": meta.run_id if meta else None,
                "quality_gate_status": meta.quality_gate_status if meta else None,
                "tracking_uri": redact_tracking_uri(self.tracking_uri),
                "loaded_at_utc": meta.loaded_at_utc if meta else None,
                "promoted_at_utc": meta.promoted_at_utc if meta else None,
                "rolled_back_at_utc": meta.rolled_back_at_utc if meta else None,
                "last_error": self._last_error,
                "last_error_at_utc": self._last_error_at_utc,
            }

    def predict(self, features: Dict[str, Any]) -> Tuple[float, ModelMetadata]:
        """Run single-record inference with output integrity verification (QG-05)."""
        model, metadata = self.get_snapshot()
        if model is None or metadata is None:
            raise ModelNotLoadedError(
                f"No active model loaded for '{self.model_name}@{self.alias}'."
            )

        input_df = prepare_input_dataframe(features)
        raw_preds = np.asarray(model.predict(input_df), dtype=float)
        if raw_preds.size != 1:
            raise PredictionIntegrityError(
                f"Expected exactly 1 prediction, received {raw_preds.size}."
            )

        pred_value = float(raw_preds[0])
        if not math.isfinite(pred_value) or pred_value <= 0.0:
            raise PredictionIntegrityError(
                f"Model produced invalid sale price prediction: {pred_value!r}."
            )

        return round(pred_value, 2), metadata