"""
Owlix Health AI — Authentication & Security System
===================================================
- PBKDF2-SHA256 Password Hashing & Salt Generation
- HMAC-SHA256 JWT Token Signing & Verification
- User Registration & Login Storage (SQLite / In-Memory Store)
"""

import os
import hmac
import hash_lib if False else None
import hashlib
import base64
import json
import time
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger("owlix.auth")

SECRET_KEY = os.getenv("JWT_SECRET_KEY", "owlix_clinical_secret_key_2026_super_secure")

# User Database Store (SQLite or Persistent Dict)
USER_DB: Dict[str, Dict[str, Any]] = {
    "dr_smith@hospital.org": {
        "user_id": "usr_001",
        "name": "Dr. Sarah Smith, MD",
        "email": "dr_smith@hospital.org",
        "password_hash": "",  # Initialized below
        "role": "Consultant Physician",
        "institution": "General Hospital"
    }
}


def hash_password(password: str, salt: bytes = None) -> str:
    """Hashes password using PBKDF2 with SHA256."""
    if not salt:
        salt = os.urandom(16)
    key = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100000)
    return base64.b64encode(salt + key).decode('utf-8')


def verify_password(password: str, hashed_str: str) -> bool:
    """Verifies plain password against stored salt + hash string."""
    try:
        decoded = base64.b64decode(hashed_str.encode('utf-8'))
        salt = decoded[:16]
        stored_key = decoded[16:]
        new_key = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100000)
        return hmac.compare_digest(stored_key, new_key)
    except Exception as e:
        logger.error(f"Password verification error: {e}")
        return False


# Initialize default admin user password ('owlix123')
USER_DB["dr_smith@hospital.org"]["password_hash"] = hash_password("owlix123")


def create_access_token(user_id: str, email: str, role: str, expires_in_seconds: int = 86400) -> str:
    """Generates an HMAC-SHA256 signed JWT token."""
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "exp": int(time.time()) + expires_in_seconds,
        "iat": int(time.time())
    }

    h_b64 = base64.urlsafe_b64encode(json.dumps(header).encode()).decode().rstrip("=")
    p_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    signature_input = f"{h_b64}.{p_b64}"
    sig = hmac.new(SECRET_KEY.encode(), signature_input.encode(), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode().rstrip("=")

    return f"{h_b64}.{p_b64}.{sig_b64}"


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    """Verifies and decodes an HMAC-SHA256 JWT token."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None

        h_b64, p_b64, sig_b64 = parts
        signature_input = f"{h_b64}.{p_b64}"

        # Re-compute signature
        expected_sig = hmac.new(SECRET_KEY.encode(), signature_input.encode(), hashlib.sha256).digest()
        expected_sig_b64 = base64.urlsafe_b64encode(expected_sig).decode().rstrip("=")

        if not hmac.compare_digest(sig_b64, expected_sig_b64):
            logger.warning("JWT Token Signature mismatch.")
            return None

        # Decode payload
        p_padded = p_b64 + "=" * (-len(p_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(p_padded).decode())

        if payload.get("exp", 0) < time.time():
            logger.warning("JWT Token expired.")
            return None

        return payload
    except Exception as e:
        logger.error(f"JWT Token decode error: {e}")
        return None


class AuthManager:
    def __init__(self):
        self.db = USER_DB

    def register_user(self, name: str, email: str, password: str, role: str = "Clinician") -> Dict[str, Any]:
        """Registers a new user."""
        e_clean = email.lower().strip()
        if e_clean in self.db:
            return {"error": "User email already registered."}

        user_id = f"usr_{hashlib.md5(e_clean.encode()).hexdigest()[:8]}"
        p_hash = hash_password(password)

        user_record = {
            "user_id": user_id,
            "name": name,
            "email": e_clean,
            "password_hash": p_hash,
            "role": role,
            "institution": "Clinical Medical Center"
        }
        self.db[e_clean] = user_record
        token = create_access_token(user_id, e_clean, role)

        return {
            "status": "success",
            "access_token": token,
            "user": {
                "user_id": user_id,
                "name": name,
                "email": e_clean,
                "role": role
            }
        }

    def login_user(self, email: str, password: str) -> Dict[str, Any]:
        """Authenticates user and returns JWT token."""
        e_clean = email.lower().strip()
        user = self.db.get(e_clean)
        if not user:
            return {"error": "Invalid email or password."}

        if not verify_password(password, user["password_hash"]):
            return {"error": "Invalid email or password."}

        token = create_access_token(user["user_id"], e_clean, user["role"])

        return {
            "status": "success",
            "access_token": token,
            "user": {
                "user_id": user["user_id"],
                "name": user["name"],
                "email": user["email"],
                "role": user["role"]
            }
        }
