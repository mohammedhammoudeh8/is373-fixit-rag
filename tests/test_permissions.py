"""The web app has no way to import or change sources; only the server command can."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_no_web_route_can_import_or_write():
    for method in ("post", "put", "delete"):
        for path in ("/import", "/import-record", "/sources", "/api/import"):
            r = getattr(client, method)(path)
            assert r.status_code in (404, 405), (method, path, r.status_code)


def test_server_secrets_are_not_served():
    for path in ("/.env", "/data/fixit.sqlite3", "/app/llm.py"):
        assert client.get(path).status_code == 404
