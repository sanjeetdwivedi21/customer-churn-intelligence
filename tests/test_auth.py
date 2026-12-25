"""Sign-in: the API refuses everything except /health and /auth/* until a valid token is sent."""
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from api.auth import AuthConfig, FailureLimiter, parse_users  # noqa: E402
from api.auth_hash import hash_password, verify_password  # noqa: E402
from api.main import create_app  # noqa: E402
from tests.test_api import FakeService  # noqa: E402

ORIGIN = {"Origin": "https://churn-app.vercel.app"}


@pytest.fixture
def secured(monkeypatch):
    monkeypatch.setenv("AUTH_USERS", f"Alice:wonderland,bob:{hash_password('builder')}")
    monkeypatch.setenv("AUTH_SECRET", "unit-test-secret")
    monkeypatch.setenv("CORS_ORIGIN_REGEX", r"https://.*[.]vercel[.]app")
    with TestClient(create_app(service_factory=FakeService)) as client:
        yield client


def _login(client, user="alice", password="wonderland"):
    return client.post("/auth/login", json={"username": user, "password": password})


def test_without_users_the_api_stays_open(monkeypatch):
    monkeypatch.delenv("AUTH_USERS", raising=False)
    with TestClient(create_app(service_factory=FakeService)) as client:
        assert client.get("/auth/status").json() == {"required": False}
        assert client.get("/dashboard/meta").status_code == 200
        assert _login(client).status_code == 400


def test_everything_but_health_and_login_needs_a_token(secured):
    assert secured.get("/auth/status").json() == {"required": True}
    assert secured.get("/health").status_code == 200                       # for the host's health check
    for path in ("/dashboard/meta", "/docs", "/openapi.json", "/auth/me"):
        response = secured.get(path)
        assert response.status_code == 401 and response.json() == {"detail": "Please sign in."}, path
    assert secured.post("/dashboard/overview", json={}).status_code == 401
    assert secured.post("/dashboard/upload/score", files={"file": ("a.csv", b"x", "text/csv")}).status_code == 401


def test_signing_in_gives_a_token_that_opens_the_dashboard(secured):
    body = _login(secured, "ALICE", "wonderland").json()                   # names are case-insensitive
    assert body["user"] == "alice" and body["expires_in"] == 8 * 3600
    auth = {"Authorization": f"Bearer {body['token']}"}
    assert secured.get("/auth/me", headers=auth).json() == {"user": "alice"}
    assert secured.get("/dashboard/meta", headers=auth).status_code == 200
    assert secured.get("/dashboard/meta", headers={"Authorization": "Bearer nonsense"}).status_code == 401
    assert secured.get("/dashboard/meta", headers={"Authorization": body["token"]}).status_code == 401   # no "Bearer"


def test_hashed_passwords_work_and_wrong_ones_do_not(secured):
    assert _login(secured, "bob", "builder").status_code == 200
    for user, password in (("bob", "wrong"), ("alice", ""), ("nobody", "x")):
        response = _login(secured, user, password)
        assert response.status_code == 401 and response.json()["detail"] == "Incorrect username or password."


def test_repeated_wrong_passwords_lock_the_name_out_for_a_while(secured):
    for _ in range(5):
        assert _login(secured, "alice", "nope").status_code == 401
    assert _login(secured, "alice", "wonderland").status_code == 429       # even the right password waits
    assert _login(secured, "bob", "builder").status_code == 200            # other people are not affected


def test_tokens_expire_and_cannot_be_forged(monkeypatch):
    cfg = AuthConfig({"alice": "pw"}, b"secret", ttl_hours=1)
    token = cfg.make_token("alice")
    assert cfg.read_token(token) == "alice"
    body, signature = token.split(".")
    assert cfg.read_token(f"{body}.{signature[:-2]}xx") is None
    assert AuthConfig({"alice": "pw"}, b"another-secret").read_token(token) is None
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 7200)
    assert cfg.read_token(token) is None                                   # two hours later
    assert AuthConfig({}, b"s").read_token(token) is None


def test_a_token_stops_working_when_the_user_is_removed():
    token = AuthConfig({"alice": "pw"}, b"s").make_token("alice")
    assert AuthConfig({"bob": "pw"}, b"s").read_token(token) is None


def test_browser_can_read_a_401_and_preflight_is_allowed(secured):
    denied = secured.get("/dashboard/meta", headers=ORIGIN)
    assert denied.status_code == 401 and denied.headers["access-control-allow-origin"] == ORIGIN["Origin"]
    preflight = secured.options("/dashboard/overview", headers={
        **ORIGIN, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization,content-type"})
    assert preflight.status_code == 200 and "authorization" in preflight.headers["access-control-allow-headers"].lower()


def test_user_list_parsing_and_hashing_helpers():
    assert parse_users(" Alice : pw1 ,bob:p:w2,,broken,:x,y:") == {"alice": "pw1", "bob": "p:w2"}
    stored = hash_password("s3cret")
    assert stored.startswith("pbkdf2_sha256$") and verify_password("s3cret", stored) and not verify_password("S3cret", stored)
    assert verify_password("plain", "plain") and not verify_password("plain", "other")
    assert not verify_password("x", "pbkdf2_sha256$garbage")


def test_failure_limiter_window(monkeypatch):
    limiter = FailureLimiter(per_user=2, overall=3, window=60)
    limiter.fail("a"); assert not limiter.blocked("a")
    limiter.fail("a"); assert limiter.blocked("a") and not limiter.blocked("b")
    limiter.fail("b"); assert limiter.blocked("c")                         # 3 failures overall locks everyone
    limiter.clear("a")
    clock = time.monotonic()
    monkeypatch.setattr("api.auth.time.monotonic", lambda: clock + 120)
    assert not limiter.blocked("a") and not limiter.blocked("c")           # the window has passed
