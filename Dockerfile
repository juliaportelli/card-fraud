
FROM python:3.12-slim

WORKDIR /app
ENV CARD_FRAUD_PROJECT_ROOT=/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir --no-deps .

COPY config/ ./config/
COPY models/packaged_velocity.joblib ./models/packaged_velocity.joblib
COPY evidence/feature_schema.json ./evidence/feature_schema.json

RUN useradd --create-home appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "card_fraud.api:app", "--host", "0.0.0.0", "--port", "8000"]
