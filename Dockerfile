FROM python:3.12-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY alembic.ini .
COPY alembic alembic
COPY app app
COPY scripts scripts

# Uploaded PDFs live here; mount a persistent volume (or bucket mount) on it.
VOLUME /srv/uploads
RUN useradd --system app && mkdir -p /srv/uploads && chown app /srv/uploads
USER app

EXPOSE 8000
# Migrations run on start, so a new image never serves against an old schema.
# --proxy-headers: the container sits behind the HTTPS load balancer / reverse proxy.
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers"]
