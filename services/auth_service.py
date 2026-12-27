
import sqlite3
import secrets

from datetime import datetime, timedelta, timezone
from contextlib import closing

from pwdlib import PasswordHash

from core.database import get_connection


# ----------------------------------
# PASSWORD HASHING
# ----------------------------------

password_hasher = PasswordHash.recommended()


def hash_password(password: str) -> str:
    """Securely hash a password using Argon2."""
    return password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a password against its stored hash."""

    try:
        return password_hasher.verify(password, password_hash)
    except Exception:
        return False


# ----------------------------------
# USER OPERATIONS
# ----------------------------------

def get_user_by_email(email: str):
    """Retrieve a registered user using their email."""

    normalized_email = email.strip().lower()

    with closing(get_connection()) as connection:
        row = connection.execute("""
            SELECT id, name, email, password_hash, is_active, created_at
            FROM users
            WHERE email = ?
        """, (normalized_email,)).fetchone()

    return dict(row) if row else None


def get_user_by_id(user_id: int):
    """Retrieve a registered user using their ID."""

    with closing(get_connection()) as connection:
        row = connection.execute("""
            SELECT id, name, email, password_hash, is_active, created_at
            FROM users
            WHERE id = ?
        """, (user_id,)).fetchone()

    return dict(row) if row else None


def register_user(name: str, email: str, password: str):
    """Create a new registered user."""

    name = name.strip()
    email = email.strip().lower()

    if not name:
        raise ValueError("Name cannot be empty.")

    if not email:
        raise ValueError("Email cannot be empty.")

    if len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")

    password_hash = hash_password(password)

    try:
        with closing(get_connection()) as connection:
            with connection:
                cursor = connection.execute("""
                    INSERT INTO users (
                        name,
                        email,
                        password_hash
                    )
                    VALUES (?, ?, ?)
                """, (name, email, password_hash))

                user_id = cursor.lastrowid

    except sqlite3.IntegrityError:
        raise ValueError("An account with this email already exists.")

    return get_user_by_id(user_id)


def authenticate_user(email: str, password: str):
    """Authenticate a registered user."""

    user = get_user_by_email(email)

    if not user:
        return None

    if not user["is_active"]:
        return None

    if not verify_password(password, user["password_hash"]):
        return None

    return user


# ----------------------------------
# GUEST SESSION OPERATIONS
# ----------------------------------

def _current_timestamp():
    """Return a SQLite-compatible UTC timestamp."""

    return datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def create_guest_session(max_age_seconds: int):
    """Create a temporary guest workspace."""

    guest_id = secrets.token_urlsafe(32)

    now = datetime.now(timezone.utc)
    expires_at = (
        now + timedelta(seconds=max_age_seconds)
    ).strftime("%Y-%m-%d %H:%M:%S")

    with closing(get_connection()) as connection:
        with connection:
            connection.execute("""
                INSERT INTO guest_sessions (
                    guest_id,
                    last_activity,
                    expires_at
                )
                VALUES (?, ?, ?)
            """, (
                guest_id,
                now.strftime("%Y-%m-%d %H:%M:%S"),
                expires_at
            ))

    return {
        "guest_id": guest_id,
        "expires_at": expires_at
    }


def get_guest_session(guest_id: str):
    """Retrieve a guest session only if it is still valid."""

    if not guest_id:
        return None

    with closing(get_connection()) as connection:
        row = connection.execute(
            """
            SELECT guest_id, created_at, last_activity, expires_at
            FROM guest_sessions
            WHERE guest_id = ?
            """,
            (guest_id,)
        ).fetchone()

    if not row:
        return None

    guest = dict(row)

    if guest["expires_at"] <= _current_timestamp():
        return None

    return guest


def get_expired_guest_sessions():
    """Return expired guest IDs without deleting their records."""

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT guest_id
            FROM guest_sessions
            WHERE expires_at <= ?
            """,
            (_current_timestamp(),)
        ).fetchall()

    return [row["guest_id"] for row in rows]

def update_guest_activity(guest_id: str):
    """Update the last activity timestamp of a guest."""

    if not guest_id:
        return False

    with closing(get_connection()) as connection:
        with connection:
            cursor = connection.execute("""
                UPDATE guest_sessions
                SET last_activity = ?
                WHERE guest_id = ?
                  AND expires_at > ?
            """, (
                _current_timestamp(),
                guest_id,
                _current_timestamp()
            ))

    return cursor.rowcount > 0


def delete_guest_session(guest_id: str):
    """Delete a guest session and its associated records."""

    if not guest_id:
        return False

    with closing(get_connection()) as connection:
        with connection:
            cursor = connection.execute("""
                DELETE FROM guest_sessions
                WHERE guest_id = ?
            """, (guest_id,))

    return cursor.rowcount > 0


def delete_expired_guest_sessions():
    """Remove expired guest sessions and their associated records."""

    with closing(get_connection()) as connection:
        with connection:
            cursor = connection.execute("""
                DELETE FROM guest_sessions
                WHERE expires_at <= ?
            """, (_current_timestamp(),))

    return cursor.rowcount
