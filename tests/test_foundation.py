import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from app import auth, main
from app.config import settings
from app.db import engine
from app.main import app

client = TestClient(app)


def test_health_reaches_db():
    assert client.get("/health").json() == {"status": "ok"}


def test_migrations_applied():
    tables = set(inspect(engine).get_table_names())
    assert {"papers", "paper_pages", "conversations", "messages", "citations", "answer_traces", "ratings", "reports",
            "user_profiles", "canned_messages", "branches", "stats_daily", "user_days"} <= tables


def test_auth_rejects_missing_and_unknown_user():
    assert client.get("/me").status_code == 401
    assert client.get("/me", headers={"X-Dev-User": "nobody"}).status_code == 401


def test_demo_pages_are_served():
    for path in ("/", "/static/admin.html"):
        r = client.get(path)
        assert r.status_code == 200 and "<!DOCTYPE html>" in r.text


def test_auth_returns_dev_user():
    r = client.get("/me", headers={"X-Dev-User": "admin-2"})
    assert r.status_code == 200 and r.json()["role"] == "admin"


# ---- production auth and config ----

@pytest.fixture
def jwt_mode(monkeypatch):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setattr(settings, "dev_login", False)
    monkeypatch.setattr(settings, "jwt_jwks_url", "https://accounts.invalid/jwks")
    monkeypatch.setattr(settings, "jwt_issuer", "clinic-app")
    monkeypatch.setattr(auth, "_signing_key", lambda token: key.public_key())

    def token(signer=key, **claims):
        payload = {"sub": "u-77", "iss": "clinic-app", "exp": time.time() + 60, **claims}
        return {"Authorization": "Bearer " + jwt.encode(payload, signer, algorithm="RS256")}
    return token


def test_jwt_login_maps_user_and_admin_roles(jwt_mode):
    assert client.get("/me", headers=jwt_mode()).json() == {"id": "u-77", "name": "", "role": "pengguna"}
    assert client.get("/me", headers=jwt_mode(role="admin_chatbot")).json()["role"] == "admin"
    assert client.get("/admin/papers", headers=jwt_mode(role="dokter")).status_code == 403


def test_jwt_rejects_bad_tokens_and_the_dev_header(jwt_mode):
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    assert client.get("/me", headers=jwt_mode(signer=other)).status_code == 401      # wrong signature
    assert client.get("/me", headers=jwt_mode(exp=time.time() - 5)).status_code == 401
    assert client.get("/me", headers=jwt_mode(iss="someone-else")).status_code == 401
    assert client.get("/me", headers={"Authorization": "Bearer garbage"}).status_code == 401
    assert client.get("/me", headers={"X-Dev-User": "admin-1"}).status_code == 401  # dev login is off


def test_production_refuses_to_start_half_configured(monkeypatch):
    main.check_production_config()  # dev mode: fine
    monkeypatch.setattr(settings, "dev_login", False)
    monkeypatch.setattr(settings, "jwt_jwks_url", "")
    monkeypatch.setattr(settings, "message_key", "")
    with pytest.raises(RuntimeError, match="JWT_JWKS_URL, MESSAGE_KEY"):
        main.check_production_config()
