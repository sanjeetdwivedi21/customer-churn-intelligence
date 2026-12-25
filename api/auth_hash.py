"""Password hashing with the standard library only, so it also runs on a laptop with no packages.

    python -m api.auth_hash            # asks for a password and prints a hash to put in AUTH_USERS
    python -m api.auth_hash alice      # prints a complete  alice:<hash>  entry
"""
import base64
import getpass
import hashlib
import hmac
import os
import sys

ALGORITHM = "pbkdf2_sha256"
ITERATIONS = 240_000


def hash_password(password: str, iterations: int = ITERATIONS, salt: bytes | None = None) -> str:
    salt = salt if salt is not None else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"{ALGORITHM}${iterations}${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    """Check a password against a stored hash, or against a plain password (fine for a quick demo)."""
    if not stored.startswith(ALGORITHM + "$"):
        return hmac.compare_digest(password.encode(), stored.encode())
    try:
        _, iterations, salt, expected = stored.split("$")
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.b64decode(salt), int(iterations))
        return hmac.compare_digest(digest, base64.b64decode(expected))
    except (ValueError, TypeError):
        return False


if __name__ == "__main__":
    first = getpass.getpass("Password: ")
    if first != getpass.getpass("Repeat it: "):
        sys.exit("The two passwords differ.")
    hashed = hash_password(first)
    print(f"{sys.argv[1]}:{hashed}" if len(sys.argv) > 1 else hashed)
