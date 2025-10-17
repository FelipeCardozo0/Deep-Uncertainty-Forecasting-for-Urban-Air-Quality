# Production-grade PM2.5 Forecasting Container
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Create non-root user
RUN useradd -m -u 1000 pm25user && \
    chown -R pm25user:pm25user /app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files
COPY --chown=pm25user:pm25user requirements.txt pyproject.toml ./

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY --chown=pm25user:pm25user src/ ./src/
COPY --chown=pm25user:pm25user configs/ ./configs/

# Install package
RUN pip install --no-cache-dir -e .

# Create data directories
RUN mkdir -p data/raw data/interim data/processed reports/figures reports/metrics reports/memo && \
    chown -R pm25user:pm25user data reports

# Switch to non-root user
USER pm25user

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Default command
CMD ["python", "-m", "pm25.cli", "--help"]

