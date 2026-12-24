# Modified from entbappy's tutorial project. See NOTICE and CHANGES.md.
FROM python:3.11-slim

WORKDIR /app

# DEMO_MODE is off in the image: it will not start without access keys unless you ask for the demo.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    DEMO_MODE=false

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Named one by one so that nothing else in the folder can end up in the image.
COPY LICENSE NOTICE ingest_sample_kb.py ./
COPY app app
COPY static static
COPY templates templates
COPY data/sample_kb data/sample_kb

RUN useradd --create-home --uid 10001 app \
    && mkdir -p data/runtime \
    && chown app data/runtime
USER app
VOLUME /app/data/runtime

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ['PORT'], timeout=3)"

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
