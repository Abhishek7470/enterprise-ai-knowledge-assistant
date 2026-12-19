"""Users, login tokens and document permissions.

Run `python auth.py` once to set the passwords.
"""
import hashlib
import hmac
import json
import secrets
import time
from getpass import getpass
from pathlib import Path

USERS_FILE = Path("users.json")  # keep this out of Git
TOKEN_HOURS = 8

# Who can read each document. "admin" reads everything.
# A file not listed here is visible to admin only.
ACCESS = {
    "hr_policy.pdf": {"hr"},
    "travel_policy.pdf": {"hr", "employee"},
    "it_policy.pdf": {"hr", "employee"},
}

_tokens = {}  # token -> (role, expiry); cleared when the API restarts


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000).hex()


def login(username, password):
    users = json.loads(USERS_FILE.read_text()) if USERS_FILE.exists() else {}
    user = users.get(username)
    if not user or not hmac.compare_digest(user["hash"], hash_password(password, user["salt"])):
        return None
    token = secrets.token_urlsafe(32)
    _tokens[token] = (username, time.time() + TOKEN_HOURS * 3600)
    return token, username  # each username is also its role


def role_for(token):
    role, expiry = _tokens.get(token, (None, 0))
    return role if time.time() < expiry else None


def can_read(role, filename):
    return role == "admin" or role in ACCESS.get(filename, set())


if __name__ == "__main__":
    users = {}
    for name in ("admin", "hr", "employee"):
        salt = secrets.token_hex(16)
        users[name] = {"salt": salt, "hash": hash_password(getpass(f"Password for {name}: "), salt)}
    USERS_FILE.write_text(json.dumps(users, indent=2))
    print("Saved users.json")
