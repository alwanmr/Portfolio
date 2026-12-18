# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/appuser

WORKDIR /app

# Install Python dependencies first for optimal Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only runtime configuration and application packages
COPY config.yaml ./config.yaml
COPY app/ ./app/
COPY src/ ./src/

# Create unprivileged user and pre-own /mlflow so named volumes initialize writable
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /mlflow/mlartifacts \
    && chown -R appuser:appuser /app /mlflow /home/appuser

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]