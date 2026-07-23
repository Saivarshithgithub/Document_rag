FROM python:3.12-slim

WORKDIR /app

# Disable pip's wheel cache — keeps the image small (no ~/.cache/pip layer).
ENV PIP_NO_CACHE_DIR=1
# Force stdout/stderr to be unbuffered so container logs stream in real time.
ENV PYTHONUNBUFFERED=1

# Install dependencies, then remove the manifest so it isn't shipped in the image.
COPY app/requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    rm requirements.txt

# Copy application code
COPY app/ .

EXPOSE 8000

# Run as a non-root user belonging to an explicit group.
RUN groupadd --system appgroup && \
    useradd --system --no-create-home --shell /bin/false --gid appgroup appuser
USER appuser:appgroup

ENTRYPOINT ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
