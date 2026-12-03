FROM python:3.13-slim
LABEL org.opencontainers.image.source="https://github.com/Pen20/industrial-pasteurization-mlops"

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements-serving.txt .

RUN pip install --no-cache-dir \
    -r requirements-serving.txt

COPY configs/ configs/
COPY serving/ serving/
COPY src/ src/
COPY dashboard/ dashboard/
COPY tests/ tests/

EXPOSE 5000 8000 8501

CMD ["uvicorn", "serving.app:app", \
     "--host", "0.0.0.0", "--port", "8000"]
