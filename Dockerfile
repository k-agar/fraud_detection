FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY fraud/ fraud/
COPY sql/ sql/
COPY web/ web/
COPY models/ models/
COPY scripts/ scripts/
RUN useradd --create-home --uid 10001 appuser && mkdir -p data artifacts && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
CMD ["uvicorn", "fraud.api:app", "--host", "0.0.0.0", "--port", "8000"]
