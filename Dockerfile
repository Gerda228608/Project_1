FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2

WORKDIR /app

COPY requirements-service.txt ./
RUN pip install --no-cache-dir -r requirements-service.txt \
    && groupadd --system --gid 10001 geowatch \
    && useradd --system --uid 10001 --gid geowatch --no-create-home geowatch

COPY geowatch/ geowatch/
COPY alembic.ini ./
COPY migrations/ migrations/
COPY artifacts/insar/hgb.joblib artifacts/insar/experiments.json artifacts/insar/

USER geowatch
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "geowatch.main:app", "--host", "0.0.0.0"]
