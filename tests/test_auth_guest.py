"""Demo guest mode of the API sign-in (AUTH_ALLOW_ANY). A tiny app is built per test, so no model is loaded."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.auth import guest_name, install_auth  # noqa: E402


def make_client(monkeypatch, users="", allow_any=False):
    monkeypatch.setenv("AUTH_USERS", users)
    monkeypatch.setenv("AUTH_ALLOW_ANY", "1" if allow_any else "")
    monkeypatch.setenv("AUTH_SECRET", "test-secret-for-the-guest-tests")
    app = FastAPI()

    @app.get("/private")
    def private() -> dict:
        return {"secret": "data"}

    install_auth(app)
    return TestClient(app)


def login(client, name, password):
    return client.post("/auth/login", json={"username": name, "password": password})


def test_guest_mode_is_off_by_default(monkeypatch):
    client = make_client(monkeypatch, users="demo:secret")
    assert client.get("/auth/status").json() == {"required": True}        # no extra key when guest mode is off
    assert login(client, "someone", "anything").status_code == 401


def test_any_name_and_password_signs_in_as_a_guest(monkeypatch):
    client = make_client(monkeypatch, allow_any=True)
    assert client.get("/auth/status").json() == {"required": True, "open_demo": True}
    assert client.get("/private").status_code == 401                      # still protected without a token

    answer = login(client, "  Priya   Sharma ", "whatever")
    assert answer.status_code == 200 and answer.json()["user"] == "priya sharma"
    assert answer.json()["guest"] is True

    headers = {"Authorization": f"Bearer {answer.json()['token']}"}
    assert client.get("/private", headers=headers).json() == {"secret": "data"}
    assert client.get("/auth/me", headers=headers).json() == {"user": "priya sharma"}


def test_real_accounts_still_need_their_password_in_guest_mode(monkeypatch):
    client = make_client(monkeypatch, users="demo:secret", allow_any=True)
    assert login(client, "demo", "wrong").status_code == 401
    assert login(client, "DEMO ", "wrong").status_code == 401           # a tidied-up spelling is not a new guest
    assert login(client, "demo", "secret").status_code == 200
    assert login(client, "someone-else", "x").json()["guest"] is True


def test_an_empty_name_or_password_is_refused(monkeypatch):
    client = make_client(monkeypatch, allow_any=True)
    assert login(client, "", "x").status_code == 400
    assert login(client, "bob", "").status_code == 400
    assert login(client, "bob", "   ").status_code == 400


def test_a_tampered_token_is_refused(monkeypatch):
    client = make_client(monkeypatch, allow_any=True)
    token = login(client, "bob", "x").json()["token"]
    for bad in (token + "x", token[:-3], "garbage"):
        assert client.get("/private", headers={"Authorization": f"Bearer {bad}"}).status_code == 401


def test_guest_names_are_tidied():
    assert guest_name("  Alice   SMITH ") == "alice smith"
    assert guest_name("a\x00b\x07c") == "abc"
    assert len(guest_name("x" * 100)) == 40