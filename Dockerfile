FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY data/ ./data/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

RUN useradd --create-home --shell /bin/bash verifier \
    && chown -R verifier:verifier /app

USER verifier

CMD ["pytest", "-v"]
