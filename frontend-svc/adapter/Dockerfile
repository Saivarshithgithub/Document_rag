# ---------------------------------------------------------
# STAGE 1: The Builder - install dependencies using pre-built wheels only
# ---------------------------------------------------------
FROM python:3.14-alpine3.21 AS builder

WORKDIR /build

COPY requirements.txt .

RUN pip install --no-cache-dir --target=/deps -r requirements.txt

# ---------------------------------------------------------
# STAGE 2: The Runtime
# ---------------------------------------------------------
FROM python:3.14-alpine3.21

WORKDIR /app

# Copy compiled packages (including pydantic-core native extensions) from builder
COPY --from=builder /deps /deps

COPY *.py ./

EXPOSE 8001

ENV PYTHONPATH=/deps
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]