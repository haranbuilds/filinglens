import time
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

_bearer = HTTPBearer(auto_error=False)

def mint_tenant_jwt(tenant_id: str, expires_in_s: int = 3600, secret: str | None = None) -> str:
    now = int(time.time())
    payload = {
        "sub": f"user@{tenant_id}",
        "tenant_id": tenant_id,
        "iat": now,
        "exp": now + expires_in_s,
    }
    return jwt.encode(payload, secret or settings.jwt_secret, algorithm=settings.jwt_algorithm)

def require_tenant_id(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    if creds is None or creds.scheme.lower() != "bearer" or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer JWT",
        )
    try:
        payload = jwt.decode(
            creds.credentials,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "tenant_id"]},
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid JWT: {exc}",
        ) from exc

    tenant_id = payload.get("tenant_id")
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid tenant_id claim",
        )
    return tenant_id.strip()

def format_untrusted_context(rows: list[tuple[int, str, int, str, float]]) -> str:
    blocks: list[str] = []
    for cid, doc_id, page, text, _ in rows:
        # Prevent XML closing-tag breakout injection inside untrusted PDF text
        safe_body = text.replace("</untrusted_filing_excerpt>", "[REDACTED_CLOSING_TAG]")
        blocks.append(
            f'<untrusted_filing_excerpt chunk_id="{cid}" doc_id="{doc_id}" page="{page}">\n'
            f"{safe_body}\n"
            f"</untrusted_filing_excerpt>"
        )
    return "\n\n".join(blocks)
