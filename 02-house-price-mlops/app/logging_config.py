"""
Structured JSON logging configuration for the House Price Prediction API.

Features:
  - Single-line JSON output to stdout with consistent schema
  - Request correlation via contextvars (request_id)
  - Automatic redaction of sensitive keys, Bearer tokens, URI credentials,
    and the configured ADMIN_TOKEN value
  - Suppression of duplicate plain-text Uvicorn access logs
"""

from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import os
import re
import sys
from typing import Any, Dict, Optional

SERVICE_NAME = "house-price-api"

request_id_ctx: ContextVar[Optional[str]] = ContextVar("request_id", default=None)

_SENSITIVE_KEY_TOKENS = {
    "admin_token",
    "x_admin_token",
    "authorization",
    "proxy_authorization",
    "password",
    "passwd",
    "secret",
    "api_key",
    "x_api_key",
    "access_token",
    "refresh_token",
    "token",
}

_URI_CREDENTIALS_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.\-]*://)([^/\s:@]+):([^/\s@]+)@"
)
_BEARER_TOKEN_RE = re.compile(
    r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]+"
)

# Standard LogRecord attribute names excluded when collecting extra structured fields
_RESERVED_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
        "event",
        "request_id",
    }
)


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _get_active_secret_values() -> list[str]:
    """Read known runtime secret values dynamically for defense-in-depth redaction."""
    secrets_list: list[str] = []
    for env_name in ("ADMIN_TOKEN", "GRAFANA_ADMIN_PASSWORD"):
        raw = os.getenv(env_name)
        if raw:
            stripped = raw.strip()
            if len(stripped) >= 4:
                secrets_list.append(stripped)
    return secrets_list


def redact_string(text: str) -> str:
    """Redact credentials, Bearer tokens, and known runtime secrets from text."""
    redacted = _URI_CREDENTIALS_RE.sub(r"\1***:***@", text)
    redacted = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", redacted)
    for secret_val in _get_active_secret_values():
        if secret_val in redacted:
            redacted = redacted.replace(secret_val, "[REDACTED]")
    return redacted


def redact_value(value: Any, key_name: Optional[str] = None) -> Any:
    """Recursively redact sensitive fields and serialize values safely for JSON."""
    if key_name and _normalize_key(key_name) in _SENSITIVE_KEY_TOKENS:
        return "[REDACTED]"
    if isinstance(value, str):
        return redact_string(value)
    if isinstance(value, dict):
        return {str(k): redact_value(v, key_name=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(item) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_string(str(value))


class JsonLogFormatter(logging.Formatter):
    """Formats Python LogRecord instances into single-line JSON objects."""

    def __init__(self, service_name: str = SERVICE_NAME) -> None:
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        timestamp_utc = datetime.fromtimestamp(
            record.created, tz=timezone.utc
        ).isoformat()
        event_name = getattr(record, "event", "log")
        req_id = getattr(record, "request_id", None) or request_id_ctx.get()

        payload: Dict[str, Any] = {
            "timestamp_utc": timestamp_utc,
            "level": record.levelname,
            "logger": record.name,
            "event": event_name,
            "service": self.service_name,
            "request_id": req_id,
            "message": redact_string(record.getMessage()),
        }

        for attr_name, attr_value in record.__dict__.items():
            if attr_name in _RESERVED_RECORD_ATTRS or attr_name.startswith("_"):
                continue
            payload[attr_name] = redact_value(attr_value, key_name=attr_name)

        if record.exc_info:
            payload["exception"] = redact_string(self.formatException(record.exc_info))
        if record.stack_info:
            payload["stack_info"] = redact_string(self.formatStack(record.stack_info))

        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(
    level: Optional[str] = None,
    service_name: str = SERVICE_NAME,
) -> None:
    """Configure root and Uvicorn loggers to emit structured JSON logs to stdout."""
    resolved_level_name = (level or os.getenv("LOG_LEVEL") or "INFO").strip().upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter(service_name=service_name))

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(resolved_level)
    root_logger.addHandler(handler)

    # Route Uvicorn server logs through the root JSON formatter without duplicates
    for logger_name in ("uvicorn", "uvicorn.error"):
        uv_logger = logging.getLogger(logger_name)
        uv_logger.handlers.clear()
        uv_logger.propagate = True
        uv_logger.setLevel(resolved_level)

    # Structured request logs are emitted by FastAPI middleware instead
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers.clear()
    access_logger.propagate = False
    access_logger.disabled = True