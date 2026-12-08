FROM python:3.12.16-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY api/requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt

COPY api/api.py /app/api/api.py
COPY models/workload_bundle.joblib /app/models/workload_bundle.joblib

USER 10001:10001

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api.api:app", "--host", "0.0.0.0", "--port", "8000"]