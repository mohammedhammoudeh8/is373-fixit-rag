FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi==0.115.6 uvicorn==0.34.0 httpx==0.28.1 python-multipart==0.0.20
COPY app ./app
COPY guides ./guides
ENV APP_DB=/srv/data/fixit.sqlite3
EXPOSE 8000
CMD ["sh", "-c", "mkdir -p /srv/data && ([ -f /srv/data/fixit.sqlite3 ] || python -m app.importer > /srv/data/last-import.json) && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
