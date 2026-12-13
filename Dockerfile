FROM node:22-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgdal-dev \
    gdal-bin \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_DEFAULT_TIMEOUT=600 \
    PIP_RETRIES=20

COPY pyproject.toml README.md ./

RUN --mount=type=cache,target=/root/.cache/pip \
    for n in 1 2 3 4; do \
      pip install --timeout 600 --retries 20 \
      "fastapi>=0.115.0" "uvicorn[standard]>=0.30.0" "pydantic>=2.7.0" \
      "pydantic-settings>=2.3.0" "pyyaml>=6.0.1" "duckdb>=1.1.0" \
      "geopandas>=1.0.0" "shapely>=2.0.4" "rasterio>=1.3.10" \
      "rio-cogeo>=5.3.0" "rioxarray>=0.17.0" "xarray>=2024.7.0" \
      "pystac-client>=0.8.2" "numpy>=1.26.0" "pandas>=2.2.0" "pyarrow>=16.0.0" \
      "ruptures>=1.1.9" "mcp>=1.2.0" "PyJWT>=2.8.0" "boto3>=1.34.0" \
      "SQLAlchemy>=2.0.25" "psycopg[binary]>=3.1.0" \
      "langgraph>=0.2.0" "langchain-core>=0.3.0" "langchain-openai>=0.2.0" \
      "celery>=5.4.0" "redis>=5.0.0" && break || { [ "$n" -eq 4 ] && exit 1; echo "Pip retry $n/4"; sleep 5; }; \
    done

COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY frontend ./frontend
COPY --from=frontend-builder /frontend/dist ./frontend/dist

RUN pip install --no-deps --no-build-isolation -e .

EXPOSE 8000

CMD ["uvicorn", "sar_copilot.main:app", "--host", "0.0.0.0", "--port", "8000"]
