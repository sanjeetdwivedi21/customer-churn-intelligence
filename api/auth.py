"""Sign-in for the API. Protects every route except /health and the /auth endpoints.

Settings (environment variables on the API host):
  AUTH_USERS        who may sign in: "alice:her-password,bob:pbkdf2_sha256$..." (hashes: python -m api.auth_hash).
                    If it is empty (and AUTH_ALLOW_ANY is off), sign-in is OFF and the API is open
                    (fine for local development).
  AUTH_SECRET       a long random string that signs the session tokens. Set it, or everyone is signed
                    out whenever the server restarts.
  AUTH_TOKEN_HOURS  how long a sign-in lasts (default 8).
  AUTH_ALLOW_ANY    "1" turns on DEMO GUEST MODE: any non-empty name and password gets in as a guest.
                    Names listed in AUTH_USERS still need their own password. This is a gate for a
                    public demo, not security: anyone can get a token.

The browser keeps the token it gets from /auth/login and sends it as "Authorization: Bearer <token>".
A token cannot be forged without AUTH_SECRET, and expires by itself.
"""
import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from collections import deque

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from starlette.responses import JSONResponse

from api.auth_hash import verify_password

log = logging.getLogger("churn.auth")
PUBLIC_PATHS = {"/health", "/auth/status", "/auth/login"}
_DUMMY = "pbkdf2_sha256$1$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
GUEST_NAME_MAX = 40


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def parse_users(raw: str) -> dict[str, str]:
    """'alice:pw1,bob:pw2' -> {'alice': 'pw1', 'bob': 'pw2'}. Names are case-insensitive."""
    users = {}
    for entry in raw.split(","):
        name, sep, secret = entry.strip().partition(":")
        name, secret = name.strip(), secret.strip()          # stray spaces from pasting are not part of the password
        if sep and name and secret:
            users[name.lower()] = secret
    return users


def guest_name(raw: str) -> str:
    """A tidy display name for a guest: lower case, single spaces, printable, at most 40 characters."""
    cleaned = " ".join("".join(ch for ch in raw if ch.isprintable()).split()).lower()
    return cleaned[:GUEST_NAME_MAX]


class FailureLimiter:
    """Locks out guessing: too many wrong passwords for one name, or too many overall."""

    def __init__(self, per_user: int = 5, overall: int = 40, window: int = 300):
        self.per_user, self.overall, self.window = per_user, overall, window
        self._users: dict[str, deque] = {}
        self._all: deque = deque()
        self._lock = threading.Lock()

    def _trim(self, queue: deque, now: float) -> None:
        while queue and now - queue[0] > self.window:
            queue.popleft()

    def blocked(self, name: str) -> bool:
        now = time.monotonic()
        with self._lock:
            self._trim(self._all, now)
            queue = self._users.get(name, deque())
            self._trim(queue, now)
            return len(queue) >= self.per_user or len(self._all) >= self.overall

    def fail(self, name: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._users.setdefault(name, deque()).append(now)
            self._all.append(now)

    def clear(self, name: str) -> None:
        with self._lock:
            self._users.pop(name, None)


class AuthConfig:
    def __init__(self, users: dict[str, str], secret: bytes, ttl_hours: float = 8.0,
                 allow_any: bool = False):
        self.users, self.secret, self.ttl = users, secret, int(ttl_hours * 3600)
        self.allow_any = allow_any

    @classmethod
    def from_env(cls) -> "AuthConfig":
        users = parse_users(os.getenv("AUTH_USERS", ""))
        allow_any = os.getenv("AUTH_ALLOW_ANY", "").strip().lower() in {"1", "true", "yes", "on"}
        secret = os.getenv("AUTH_SECRET", "")
        if (users or allow_any) and not secret:
            log.warning("AUTH_SECRET is not set: a temporary one is used and everyone is signed out on restart.")
        if allow_any:
            log.warning("AUTH_ALLOW_ANY is on: anyone can sign in as a guest. This is a demo gate, not security.")
        return cls(users, secret.encode() if secret else secrets.token_bytes(32),
                   float(os.getenv("AUTH_TOKEN_HOURS", "8")), allow_any)

    @property
    def required(self) -> bool:
        return bool(self.users) or self.allow_any

    def _sign(self, body: str) -> str:
        return _b64(hmac.new(self.secret, body.encode(), hashlib.sha256).digest())

    def make_token(self, user: str) -> str:
        body = _b64(json.dumps({"u": user, "exp": int(time.time()) + self.ttl}).encode())
        return f"{body}.{self._sign(body)}"

    def read_token(self, token: str) -> str | None:
        """The user a valid, unexpired token belongs to, else None."""
        try:
            body, signature = token.split(".")
            if not hmac.compare_digest(signature, self._sign(body)):
                return None
            data = json.loads(_unb64(body))
            user = str(data["u"])
            known = user in self.users or self.allow_any      # guests only exist in guest mode
            return user if data["exp"] > time.time() and known else None
        except (ValueError, KeyError, TypeError):
            return None


class AuthMiddleware:
    """Pure ASGI, so file uploads and gzip are untouched. Answers 401 before any route runs."""

    def __init__(self, app, cfg: AuthConfig):
        self.app, self.cfg = app, cfg

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not self.cfg.required:
            return await self.app(scope, receive, send)
        if scope["method"] == "OPTIONS" or scope["path"] in PUBLIC_PATHS:      # CORS preflight, health, login
            return await self.app(scope, receive, send)
        header = dict(scope["headers"]).get(b"authorization", b"").decode()
        user = self.cfg.read_token(header[7:]) if header[:7].lower() == "bearer " else None
        if user is None:
            response = JSONResponse({"detail": "Please sign in."}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
            return await response(scope, receive, send)
        scope.setdefault("state", {})["user"] = user
        await self.app(scope, receive, send)


class Login(BaseModel):
    username: str
    password: str


def build_router(cfg: AuthConfig, limiter: FailureLimiter) -> APIRouter:
    router = APIRouter(prefix="/auth", tags=["auth"])

    @router.get("/status")
    def status() -> dict:
        """Does this API ask for a sign-in? (The dashboard checks this on load.)"""
        answer = {"required": cfg.required}
        if cfg.allow_any:
            answer["open_demo"] = True      # only present in guest mode, so the usual answer is unchanged
        return answer

    @router.post("/login")
    def login(body: Login) -> dict:
        if not cfg.required:
            raise HTTPException(status_code=400, detail="Sign-in is not enabled on this server.")
        name = body.username.strip().lower()
        if limiter.blocked(name):
            raise HTTPException(status_code=429, detail="Too many attempts. Please wait a few minutes and try again.")
        stored = cfg.users.get(name)
        if stored is None and cfg.allow_any:
            guest = guest_name(body.username)
            if guest in cfg.users:                 # a tidied-up spelling of a real account: use the password path
                raise HTTPException(status_code=401, detail="Incorrect username or password.")
            if not guest or not body.password.strip():
                raise HTTPException(status_code=400, detail="Enter a name and a password to continue.")
            return {"token": cfg.make_token(guest), "user": guest, "expires_in": cfg.ttl, "guest": True}
        ok = verify_password(body.password, stored if stored is not None else _DUMMY)   # same work either way
        if stored is None or not ok:
            limiter.fail(name)
            raise HTTPException(status_code=401, detail="Incorrect username or password.")
        limiter.clear(name)
        return {"token": cfg.make_token(name), "user": name, "expires_in": cfg.ttl}

    @router.get("/me")
    def me(request: Request) -> dict:
        return {"user": request.state.user}

    return router


def install_auth(app) -> AuthConfig:
    """Add the sign-in routes and the guard. Call this BEFORE adding CORS, so CORS wraps it
    and the browser can read the 401 answers."""
    cfg = AuthConfig.from_env()
    app.add_middleware(AuthMiddleware, cfg=cfg)
    app.include_router(build_router(cfg, FailureLimiter()))
    app.state.auth = cfg
    if not cfg.required:
        log.warning("AUTH_USERS is not set: this API is open to anyone who knows its address.")
    return cfg