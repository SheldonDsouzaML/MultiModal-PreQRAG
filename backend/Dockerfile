FROM python:3.12-slim
ARG INSTALL_RERANKER=false
ARG INSTALL_VISUAL=false
ARG INSTALL_VERIFY=false
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
RUN EXTRAS="local,ocr" && \
    if [ "$INSTALL_RERANKER" = "true" ]; then EXTRAS="$EXTRAS,rerank"; fi && \
    if [ "$INSTALL_VISUAL" = "true" ]; then EXTRAS="$EXTRAS,visual"; fi && \
    if [ "$INSTALL_VERIFY" = "true" ]; then EXTRAS="$EXTRAS,verify"; fi && \
    pip install --no-cache-dir ".[$EXTRAS]"
RUN useradd --create-home appuser && mkdir -p /app/data && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)" || exit 1
CMD ["uvicorn","rag_compass.main:app","--host","0.0.0.0","--port","8000"]
