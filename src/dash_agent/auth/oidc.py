"""OIDC authentication provider for enterprise SSO.

Handles token validation, JWKS key rotation, and session management for
enterprise customers using Okta, Azure AD, or OneLogin as their identity
provider.

The authentication flow:
1. Client sends a bearer token in the Authorization header
2. Middleware extracts the token and calls validate_token()
3. We fetch the IdP's JWKS (cached for 1 hour) and verify the signature
4. Claims are extracted and mapped to an internal DashUser identity
5. The user identity is attached to the request context for downstream use

Token refresh (AGENT-2):
Currently, expired tokens require the user to re-authenticate. Enterprise
customers with long Dash sessions (common in all-day workflows) hit token
expiry mid-session. AGENT-2 tracks adding a background refresh flow that
extends sessions without interrupting the user. The approach is to use
the OIDC refresh_token grant when the access token is within 5 minutes
of expiry.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt

from dash_agent.config import OIDCConfig

logger = logging.getLogger(__name__)


@dataclass
class DashUser:
    user_id: str
    email: str
    org_id: str
    display_name: str
    roles: list[str] = field(default_factory=list)
    scopes: list[str] = field(default_factory=list)


class JWKSCache:
    """Caches the OIDC provider's JSON Web Key Set to avoid fetching it
    on every token validation. Keys are refreshed when the cache TTL
    expires or when a token references an unknown key ID (kid).
    """

    def __init__(self, issuer: str, ttl_seconds: int = 3600) -> None:
        self._jwks_url = f"{issuer.rstrip('/')}/.well-known/jwks.json"
        self._ttl = ttl_seconds
        self._keys: dict[str, dict[str, Any]] = {}
        self._fetched_at: float = 0

    @property
    def is_stale(self) -> bool:
        return time.monotonic() - self._fetched_at > self._ttl

    async def get_key(self, kid: str) -> dict[str, Any] | None:
        if self.is_stale or kid not in self._keys:
            await self._refresh()
        return self._keys.get(kid)

    async def _refresh(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(self._jwks_url)
                resp.raise_for_status()
                jwks = resp.json()
                self._keys = {k["kid"]: k for k in jwks.get("keys", [])}
                self._fetched_at = time.monotonic()
                logger.info("jwks_refreshed", extra={"key_count": len(self._keys)})
        except httpx.HTTPError as exc:
            logger.error("jwks_fetch_failed", extra={"url": self._jwks_url, "error": str(exc)})
            raise


class TokenValidationError(Exception):
    pass


class OIDCProvider:
    """Validates OIDC tokens and extracts Dash user identities.

    Supports multiple enterprise IdPs (Okta, Azure AD, OneLogin) by
    accepting any issuer that matches the configured OIDC issuer URL.
    Multi-tenant orgs use a per-tenant issuer mapped through the Dash
    platform's org registry.
    """

    def __init__(self, config: OIDCConfig) -> None:
        self._config = config
        self._jwks = JWKSCache(config.issuer, ttl_seconds=config.jwks_cache_ttl)

    async def validate_token(self, token: str) -> DashUser:
        try:
            unverified_header = jwt.get_unverified_header(token)
        except jwt.DecodeError as exc:
            raise TokenValidationError(f"Malformed token header: {exc}")

        kid = unverified_header.get("kid")
        if not kid:
            raise TokenValidationError("Token missing key ID (kid)")

        key_data = await self._jwks.get_key(kid)
        if key_data is None:
            raise TokenValidationError(f"Unknown key ID: {kid}")

        public_key = jwt.algorithms.RSAAlgorithm.from_jwk(key_data)

        try:
            claims = jwt.decode(
                token,
                public_key,
                algorithms=["RS256"],
                audience=self._config.audience,
                issuer=self._config.issuer,
                leeway=self._config.token_leeway_seconds,
            )
        except jwt.ExpiredSignatureError:
            raise TokenValidationError("Token has expired")
        except jwt.InvalidTokenError as exc:
            raise TokenValidationError(f"Token validation failed: {exc}")

        return self._map_claims(claims)

    def _map_claims(self, claims: dict[str, Any]) -> DashUser:
        """Map OIDC claims to a DashUser identity.

        Claim mapping follows the Dash platform convention:
        - 'sub' -> user_id
        - 'email' -> email
        - 'org_id' (custom claim) -> org_id
        - 'dash_roles' (custom claim) -> roles
        """
        return DashUser(
            user_id=claims["sub"],
            email=claims.get("email", ""),
            org_id=claims.get("org_id", "default"),
            display_name=claims.get("name", claims.get("email", "")),
            roles=claims.get("dash_roles", []),
            scopes=claims.get("scope", "").split(),
        )
