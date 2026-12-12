"""Approval tokens: a human approval is bound to the exact consequential call it approved.

The agent workflow pauses before any write. When a person approves, the API mints a token
over (run id, tool name, canonical JSON of the arguments). The MCP server recomputes it and
refuses the call if anything differs, so neither a misbehaving agent nor injected text can
turn one approval into a different write. Tokens carry an expiry and are single-purpose,
not secret-bearing: they are useless without the server-side key.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time

from pydantic import SecretStr


def canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class ApprovalSigner:
    def __init__(self, secret: SecretStr | str | None = None, ttl_s: float = 3600.0) -> None:
        raw = secret.get_secret_value() if isinstance(secret, SecretStr) else secret
        self._key = (raw or secrets.token_hex(32)).encode()
        self.ttl_s = ttl_s

    def _mac(self, run_id: str, tool: str, payload: dict, expires: int) -> str:
        msg = f"{run_id}\n{tool}\n{expires}\n{canonical(payload)}".encode()
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def sign(self, run_id: str, tool: str, payload: dict, now: float | None = None) -> str:
        expires = int((time.time() if now is None else now) + self.ttl_s)
        return f"{run_id}.{expires}.{self._mac(run_id, tool, payload, expires)}"

    def verify(self, token: str, tool: str, payload: dict, now: float | None = None) -> str:
        """Return the run id the approval belongs to, or raise ValueError."""
        try:
            run_id, expires_s, mac = token.rsplit(".", 2)
            expires = int(expires_s)
        except ValueError as exc:
            raise ValueError("malformed approval token") from exc
        if expires < (time.time() if now is None else now):
            raise ValueError("approval token expired")
        if not hmac.compare_digest(mac, self._mac(run_id, tool, payload, expires)):
            raise ValueError("approval token does not match this call (arguments changed or token forged)")
        return run_id
