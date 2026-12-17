# Multi-stage lightweight Python Dockerfile for Recommendation Serving API
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and API assets
COPY src/ ./src/
COPY api/ ./api/
RUN chmod +x /app/api/entrypoint.sh && mkdir -p /app/data/processed /app/data/raw

# Expose FastAPI port (8000 local, 7860 on Hugging Face Spaces)
EXPOSE 8000 7860

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\", \"8000\")}/health')"

# Run startup bootstrap and uvicorn server
CMD ["/app/api/entrypoint.sh"]
