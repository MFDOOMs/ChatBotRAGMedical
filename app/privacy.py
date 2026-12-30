"""NFR-04: masking of personal identifiers and encryption at rest for chat content."""
import base64
import hashlib
import os
import re
from functools import lru_cache

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sqlalchemy import Text
from sqlalchemy.types import TypeDecorator

from app.config import settings

# Order matters: a 16-digit NIK would otherwise be eaten by the phone pattern.
# Over-masking is the safe side: any 0/62-prefixed run of 9-13 digits counts as a phone number.
_MASKS = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[email]"),
    (re.compile(r"(?<!\d)\d{16}(?!\d)"), "[NIK]"),
    (re.compile(r"(?<!\d)(?:\+?62|0)(?:[\s-]?\d){8,12}(?!\d)"), "[telepon]"),
]


def mask(text: str) -> str:
    """Used on everything sent to the AI provider and on reported text shown to admins (FR-28)."""
    for pattern, label in _MASKS:
        text = pattern.sub(label, text)
    return text


def user_hash(user_id: str) -> str:
    return hashlib.sha256(user_id.encode()).hexdigest()


@lru_cache
def _key() -> bytes:
    if settings.message_key:
        key = base64.b64decode(settings.message_key)
        if len(key) != 32:
            raise ValueError("MESSAGE_KEY must be 32 bytes, base64-encoded")
        return key
    # Dev only: main.py refuses to start without MESSAGE_KEY when DEV_LOGIN is off.
    return hashlib.sha256(b"klinik-chatbot-dev-key").digest()


_PREFIX = "enc1:"


class EncryptedText(TypeDecorator):
    """AES-256-GCM per value. A value without the prefix is refused: plaintext health data must never be served as if
    it had been stored encrypted (the 2026-11-11 dev rows were encrypted in place on 2026-11-18)."""
    impl = Text
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        nonce = os.urandom(12)
        return _PREFIX + base64.b64encode(nonce + AESGCM(_key()).encrypt(nonce, value.encode(), None)).decode()

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if not value.startswith(_PREFIX):
            raise ValueError("Unencrypted value in an encrypted column")
        raw = base64.b64decode(value[len(_PREFIX):])
        return AESGCM(_key()).decrypt(raw[:12], raw[12:], None).decode()
