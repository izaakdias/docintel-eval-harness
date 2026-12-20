FROM python:3.12-slim

# Tesseract is the portable OCR backend (used automatically when Apple Vision is not available).
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --create-home app

COPY tests ./tests
COPY results ./results
COPY docs ./docs
USER app

ENV DOCINTEL_OCR=tesseract
EXPOSE 8000
# Default: run the regression eval + RAG benchmark and write a fresh report.
# Override with `docker run ... docintel serve --host 0.0.0.0` for the API.
CMD ["docintel", "demo", "--out-dir", "/tmp/docintel-out"]
