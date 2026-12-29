"""JWT tenant authentication and untrusted document prompt-injection delimiting."""

import re
import time
from typing import Annotated, TypeAlias

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

# (chunk_id, doc_id, page_num, chunk_text, retrieval_score)
RetrievedChunkRow: TypeAlias = tuple[int, str, int, str, float]

TENANT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_\-]{1,63}$")
CLOSING_EXCERPT_TAG_RE = re.compile(
    r"</\s*untrusted_filing_excerpt\b[^>]*>",
    re.IGNORECASE,
)
OPENING_EXCERPT_TAG_RE = re.compile(
    r"<\s*untrusted_filing_excerpt\b[^>]*>",
    re.IGNORECASE,
)

_WWW_AUTH_HEADER = {"WWW-Authenticate": "Bearer"}
_bearer_scheme = HTTPBearer(auto_error=False)


def _unauthorized(detail: str) -> HTTPException:
    """Build a standards-compliant 401 Unauthorized exception (RFC 6750)."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers=_WWW_AUTH_HEADER,
    )


def mint_tenant_jwt(
    tenant_id: str,
    expires_in_s: int = 3600,
    secret: str | None = None,
) -> str:
    """Mint a signed HS256 Bearer JWT scoped to a validated tenant_id."""
    clean_tid = tenant_id.strip()
    if not TENANT_ID_RE.match(clean_tid):
        raise ValueError(f"Invalid tenant_id format: {tenant_id!r}")

    now = int(time.time())
    payload = {
        "sub": f"user@{clean_tid}",
        "tenant_id": clean_tid,
        "iat": now,
        "exp": now + expires_in_s,
    }
    signing_key = secret if secret is not None else settings.jwt_secret
    return jwt.encode(payload, signing_key, algorithm=settings.jwt_algorithm)


def require_tenant_id(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
) -> str:
    """FastAPI dependency that extracts and verifies tenant_id from Bearer JWT."""
    if creds is None or creds.scheme.lower() != "bearer" or not creds.credentials:
        raise _unauthorized("Missing Bearer JWT")

    try:
        payload = jwt.decode(
            creds.credentials,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "iat", "tenant_id"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise _unauthorized("Expired Bearer JWT") from exc
    except jwt.PyJWTError as exc:
        raise _unauthorized("Invalid Bearer JWT") from exc

    raw_tid = payload.get("tenant_id")
    if not isinstance(raw_tid, str):
        raise _unauthorized("Invalid tenant_id claim")

    clean_tid = raw_tid.strip()
    if not TENANT_ID_RE.match(clean_tid):
        raise _unauthorized("Malformed tenant_id claim")

    return clean_tid


def format_untrusted_context(rows: list[RetrievedChunkRow]) -> str:
    """Wrap untrusted PDF excerpts in XML delimiters while neutralizing tag-breakout attempts."""
    blocks: list[str] = []
    for chunk_id, doc_id, page, text, _ in rows:
        safe_body = CLOSING_EXCERPT_TAG_RE.sub("[REDACTED_CLOSING_TAG]", text)
        safe_body = OPENING_EXCERPT_TAG_RE.sub("[REDACTED_OPENING_TAG]", safe_body)
        blocks.append(
            f'<untrusted_filing_excerpt chunk_id="{chunk_id}" doc_id="{doc_id}" page="{page}">\n'
            f"{safe_body}\n"
            f"</untrusted_filing_excerpt>"
        )
    return "\n\n".join(blocks)

# Financial-safe PII patterns (non-alphanumeric boundaries, zero touch on GAAP figures/years)
_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), "[REDACTED_SSN]"),
    (re.compile(r"(?<!\d)(?:\+1[\s.\-]?)?\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}(?!\d)"), "[REDACTED_PHONE]"),
    (re.compile(r"(?<!\d)(?:\d{4}[\s\-]){3}\d{4}(?!\d)"), "[REDACTED_CARD]"),
)


def scrub_pii(text: str) -> str:
    """Redact emails, SSNs, phone numbers, and payment cards before external LLM calls or trace logging."""
    cleaned = text
    for pattern, placeholder in _PII_PATTERNS:
        cleaned = pattern.sub(placeholder, cleaned)
    return cleaned

_RATE_BUCKETS: dict[str, list[float]] = {}

def check_tenant_rate_limit(tenant_id: str, max_requests: int = 120, window_s: float = 60.0) -> None:
    """Enforce per-tenant sliding-window rate limiting (raises 429 Too Many Requests with Retry-After)."""
    now = time.monotonic()
    cutoff = now - window_s
    hits = [t for t in _RATE_BUCKETS.get(tenant_id, []) if t > cutoff]
    if len(hits) >= max_requests:
        retry_after = max(1, int(window_s - (now - hits[0])) + 1)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded for tenant {tenant_id}.",
            headers={"Retry-After": str(retry_after)},
        )
    hits.append(now)
    _RATE_BUCKETS[tenant_id] = hits
