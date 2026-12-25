"""Unit tests for trust-gateway HMAC signature verification in BearerAuthMiddleware.

Covers:
- Legacy path (REQUIRE_SIGNATURE=false, no signature header)
- Signature required path with valid/invalid signatures
- Contract version mismatch
- Timestamp skew (stale, future)
- Tampered fields (user_id, method, path)
- Empty scopes -> legacy default
- Secret not configured -> 503
- Signed client name: accepted names, refused names, tampering, unsigned mode
- Every signature refusal is the same 401 on the MCP and the REST auth path
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import httpx
import pytest
import structlog
from fastapi import Depends, FastAPI
from gubbi_common.auth.gateway_signature import build_signature

from gubbi.api.v1.auth import require_scope
from gubbi.auth.strategies import TrustGatewayStrategy
from gubbi.auth_context import current_client_name, current_token_scopes, current_user_id
from gubbi.middleware.auth import BearerAuthMiddleware

TEST_GATEWAY_SECRET = bytes.fromhex("a" * 64)  # 32 bytes / 64 hex chars
TEST_USER_UUID = UUID("11111111-2222-3333-4444-555555555555")


def _now_ts() -> str:
    """Return current UTC time as ISO 8601 Z-suffixed timestamp."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _asgi_app(
    *,
    capture_scopes: list[frozenset[str] | None] | None = None,
    capture_user_id: list[UUID | None] | None = None,
    response_status: int = 200,
) -> Any:
    """Return a minimal ASGI app that optionally captures context vars."""

    async def _app(scope: dict, receive: Any, send: Any) -> None:
        if capture_scopes is not None:
            capture_scopes.append(current_token_scopes.get())
        if capture_user_id is not None:
            capture_user_id.append(current_user_id.get())
        await send(
            {
                "type": "http.response.start",
                "status": response_status,
                "headers": [],
            }
        )
        await send({"type": "http.response.body", "body": b"ok"})

    return _app


def _make_sig(
    *,
    secret: bytes = TEST_GATEWAY_SECRET,
    user_id: str = str(TEST_USER_UUID),
    scopes: str = "journal:read journal:write",
    timestamp: str | None = None,
    method: str = "GET",
    path: str = "/mcp",
) -> str:
    if timestamp is None:
        timestamp = _now_ts()
    return build_signature(secret, user_id, scopes, timestamp, method, path)


def _headers(
    *,
    user_id: str | None = str(TEST_USER_UUID),
    scopes: str = "journal:read journal:write",
    timestamp: str | None = None,
    contract_version: str | None = None,
    signature: str | None = None,
    token_fp: str = "",
) -> dict[str, str]:
    if timestamp is None:
        timestamp = _now_ts()
    hdrs: dict[str, str] = {}
    if user_id is not None:
        hdrs["X-Auth-User-Id"] = user_id
    if scopes is not None:
        hdrs["X-Auth-Scopes"] = scopes
    if timestamp is not None:
        hdrs["X-Auth-Timestamp"] = timestamp
    # Only include contract-version when signature is provided, since the legacy
    # path doesn't need it and sending it would be inaccurate.
    if contract_version is not None:
        hdrs["X-Auth-Contract-Version"] = contract_version
    elif signature is not None:
        hdrs["X-Auth-Contract-Version"] = "1"
    if token_fp:
        hdrs["X-Auth-Token-Fp"] = token_fp
    if signature is not None:
        hdrs["X-Auth-Signature"] = signature
    return hdrs


def _gw_middleware(
    gateway_secret: bytes | None,
    gateway_require_signature: bool,
    response_status: int = 200,
) -> BearerAuthMiddleware:
    """Build TrustGatewayStrategy-based middleware (helper for all tests)."""
    return BearerAuthMiddleware(
        _asgi_app(response_status=response_status),
        strategies=[
            TrustGatewayStrategy(
                gateway_secret=gateway_secret,
                gateway_require_signature=gateway_require_signature,
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Legacy path: REQUIRE_SIGNATURE=false
# ---------------------------------------------------------------------------


class TestLegacyPath:
    """REQUIRE_SIGNATURE=false with no signature header -> legacy path."""

    async def test_no_sig_no_scopes_returns_200_with_default_scopes(self) -> None:
        """Legacy path: no signature, no scopes header -> default scopes applied."""
        captured_scopes: list[frozenset[str] | None] = []

        async def capture_app(scope, receive, send):
            captured_scopes.append(current_token_scopes.get())
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        mw = BearerAuthMiddleware(
            capture_app,
            strategies=[
                TrustGatewayStrategy(
                    gateway_secret=None,
                    gateway_require_signature=False,
                ),
            ],
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get("/mcp", headers=_headers(scopes="", signature=None))
        assert resp.status_code == 200
        assert captured_scopes == [frozenset({"journal:read", "journal:write"})]

    async def test_no_sig_with_scopes_returns_200_with_parsed_scopes(self) -> None:
        """Legacy path: no signature, scopes present -> scopes parsed from header."""
        captured_scopes: list[frozenset[str] | None] = []

        async def capture_app(scope, receive, send):
            captured_scopes.append(current_token_scopes.get())
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        mw = BearerAuthMiddleware(
            capture_app,
            strategies=[
                TrustGatewayStrategy(
                    gateway_secret=None,
                    gateway_require_signature=False,
                ),
            ],
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/mcp",
                headers=_headers(scopes="journal:read", signature=None),
            )
        assert resp.status_code == 200
        assert captured_scopes == [frozenset({"journal:read"})]

    async def test_invalid_sig_triggers_verification_even_with_flag_false(self) -> None:
        """REQUIRE_SIGNATURE=false but signature present -> verification runs and fails."""
        mw = BearerAuthMiddleware(
            _asgi_app(),
            strategies=[
                TrustGatewayStrategy(
                    gateway_secret=TEST_GATEWAY_SECRET,
                    gateway_require_signature=False,
                ),
            ],
        )
        bad_sig = "0" * 64
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/mcp",
                headers=_headers(signature=bad_sig),
            )
        assert resp.status_code == 401
        assert resp.json() == {"error": "Invalid gateway signature"}

    async def test_valid_sig_with_flag_false_verifies_and_returns_200(self) -> None:
        """REQUIRE_SIGNATURE=false but valid signature present -> verification passes."""
        captured_scopes: list[frozenset[str] | None] = []

        async def capture_app(scope, receive, send):
            captured_scopes.append(current_token_scopes.get())
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        sig = _make_sig(scopes="journal:read")
        mw = BearerAuthMiddleware(
            capture_app,
            strategies=[
                TrustGatewayStrategy(
                    gateway_secret=TEST_GATEWAY_SECRET,
                    gateway_require_signature=False,
                ),
            ],
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/mcp",
                headers=_headers(scopes="journal:read", signature=sig),
            )
        assert resp.status_code == 200
        assert captured_scopes == [frozenset({"journal:read"})]


# ---------------------------------------------------------------------------
# Signature required: REQUIRE_SIGNATURE=true
# ---------------------------------------------------------------------------


class TestSignatureRequired:
    """REQUIRE_SIGNATURE=true enforces signature on all requests."""

    async def test_no_signature_returns_401(self) -> None:
        """REQUIRE_SIGNATURE=true, no signature header -> 401."""
        mw = _gw_middleware(
            gateway_secret=TEST_GATEWAY_SECRET,
            gateway_require_signature=True,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get("/mcp", headers=_headers(signature=None))
        assert resp.status_code == 401

    async def test_valid_signature_returns_200_with_scopes(self) -> None:
        """REQUIRE_SIGNATURE=true, valid signature -> 200 with parsed scopes."""
        captured_scopes: list[frozenset[str] | None] = []

        async def capture_app(scope, receive, send):
            captured_scopes.append(current_token_scopes.get())
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        sig = _make_sig(scopes="journal:read journal:write")
        mw = BearerAuthMiddleware(
            capture_app,
            strategies=[
                TrustGatewayStrategy(
                    gateway_secret=TEST_GATEWAY_SECRET,
                    gateway_require_signature=True,
                ),
            ],
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/mcp",
                headers=_headers(scopes="journal:read journal:write", signature=sig),
            )
        assert resp.status_code == 200
        assert captured_scopes == [frozenset({"journal:read", "journal:write"})]

    async def test_secret_not_configured_returns_503(self) -> None:
        """REQUIRE_SIGNATURE=true, secret=None on app.state -> 503."""
        mw = _gw_middleware(
            gateway_secret=None,
            gateway_require_signature=True,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get("/mcp", headers=_headers(signature="ignored"))
        assert resp.status_code == 503
        assert resp.json() == {"error": "gateway secret not configured"}

    async def test_wrong_contract_version_returns_401(self) -> None:
        """Contract version != 1 -> 401."""
        sig = _make_sig()
        mw = _gw_middleware(
            gateway_secret=TEST_GATEWAY_SECRET,
            gateway_require_signature=True,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/mcp",
                headers=_headers(signature=sig, contract_version="2"),
            )
        assert resp.status_code == 401
        assert resp.json() == {"error": "Unsupported X-Auth-Contract-Version"}


# ---------------------------------------------------------------------------
# Timestamp skew
# ---------------------------------------------------------------------------


class TestTimestampSkew:
    """Signature verification enforces +/-30s skew window."""

    async def test_stale_timestamp_returns_401(self) -> None:
        """Timestamp > 30s in the past -> 401."""
        now = datetime.now(UTC)
        stale_ts = (now - timedelta(seconds=31)).strftime("%Y-%m-%dT%H:%M:%SZ")
        sig = _make_sig(timestamp=stale_ts)
        mw = _gw_middleware(
            gateway_secret=TEST_GATEWAY_SECRET,
            gateway_require_signature=True,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/mcp",
                headers=_headers(signature=sig, timestamp=stale_ts),
            )
        assert resp.status_code == 401
        assert resp.json() == {"error": "Invalid gateway signature"}

    async def test_future_timestamp_returns_401(self) -> None:
        """Timestamp > 30s in the future -> 401."""
        now = datetime.now(UTC)
        future_ts = (now + timedelta(seconds=31)).strftime("%Y-%m-%dT%H:%M:%SZ")
        sig = _make_sig(timestamp=future_ts)
        mw = _gw_middleware(
            gateway_secret=TEST_GATEWAY_SECRET,
            gateway_require_signature=True,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/mcp",
                headers=_headers(signature=sig, timestamp=future_ts),
            )
        assert resp.status_code == 401
        assert resp.json() == {"error": "Invalid gateway signature"}


# ---------------------------------------------------------------------------
# Tampered fields
# ---------------------------------------------------------------------------


class TestTamperedFields:
    """Signature verification rejects tampered identity or request metadata."""

    async def test_tampered_user_id_returns_401(self) -> None:
        """Signature was built for user A, request uses user B -> 401."""
        sig = _make_sig(user_id=str(TEST_USER_UUID))
        other_uuid = UUID("22222222-3333-4444-5555-666666666666")
        mw = _gw_middleware(
            gateway_secret=TEST_GATEWAY_SECRET,
            gateway_require_signature=True,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/mcp",
                headers=_headers(
                    user_id=str(other_uuid),
                    signature=sig,
                ),
            )
        assert resp.status_code == 401
        assert resp.json() == {"error": "Invalid gateway signature"}

    async def test_tampered_method_returns_401(self) -> None:
        """Signature was built for GET, request uses POST -> 401."""
        sig = _make_sig(method="GET")
        mw = _gw_middleware(
            gateway_secret=TEST_GATEWAY_SECRET,
            gateway_require_signature=True,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/mcp",
                headers=_headers(signature=sig),
            )
        assert resp.status_code == 401
        assert resp.json() == {"error": "Invalid gateway signature"}

    async def test_tampered_path_returns_401(self) -> None:
        """Signature was built for /mcp, request uses /other -> 401."""
        sig = _make_sig(path="/mcp")
        mw = _gw_middleware(
            gateway_secret=TEST_GATEWAY_SECRET,
            gateway_require_signature=True,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/other",
                headers=_headers(signature=sig),
            )
        assert resp.status_code == 401
        assert resp.json() == {"error": "Invalid gateway signature"}


# ---------------------------------------------------------------------------
# Empty scopes
# ---------------------------------------------------------------------------


class TestEmptyScopes:
    """Empty X-Auth-Scopes header -> legacy default with warning."""

    async def test_empty_scopes_legacy_default_200(self) -> None:
        """Empty scopes header with valid sig -> 200, default scopes."""
        captured_scopes: list[frozenset[str] | None] = []

        async def capture_app(scope, receive, send):
            captured_scopes.append(current_token_scopes.get())
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        sig = _make_sig(scopes="")
        mw = BearerAuthMiddleware(
            capture_app,
            strategies=[
                TrustGatewayStrategy(
                    gateway_secret=TEST_GATEWAY_SECRET,
                    gateway_require_signature=True,
                ),
            ],
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            resp = await client.get(
                "/mcp",
                headers=_headers(scopes="", signature=sig),
            )
        assert resp.status_code == 200
        assert captured_scopes == [frozenset({"journal:read", "journal:write"})]


# ---------------------------------------------------------------------------
# Context var reset
# ---------------------------------------------------------------------------


class TestContextVarReset:
    """Context vars are reset after gateway-authenticated requests."""

    async def test_contextvars_reset_after_request(self) -> None:
        """User_id and token_scopes reset after signed gateway request."""
        sig = _make_sig()
        mw = _gw_middleware(
            gateway_secret=TEST_GATEWAY_SECRET,
            gateway_require_signature=True,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mw), base_url="http://test"
        ) as client:
            await client.get("/mcp", headers=_headers(signature=sig))
        assert current_user_id.get() is None
        assert current_token_scopes.get() is None


# ---------------------------------------------------------------------------
# Signed client name and refusals, on both auth paths
# ---------------------------------------------------------------------------

_SCOPES = "journal:read journal:write"
_REFUSED = "Invalid gateway signature"
_CLIENT_HEADER = "x-auth-client-name"

RawHeaders = list[tuple[str, str]]


def _envelope(
    *,
    client: str | None = None,
    scopes: str = _SCOPES,
    timestamp: str | None = None,
    method: str = "GET",
    path: str = "/mcp",
) -> RawHeaders:
    """Return the headers a gateway sends, signed over ``client`` but not carrying it."""
    timestamp = _now_ts() if timestamp is None else timestamp
    signature = build_signature(
        TEST_GATEWAY_SECRET, str(TEST_USER_UUID), scopes, timestamp, method, path, client=client
    )
    return [
        ("x-auth-user-id", str(TEST_USER_UUID)),
        ("x-auth-contract-version", "1"),
        ("x-auth-scopes", scopes),
        ("x-auth-timestamp", timestamp),
        ("x-auth-signature", signature),
    ]


def _with(headers: RawHeaders, **changes: str) -> RawHeaders:
    """Return ``headers`` with the named ``x-auth-`` values replaced."""
    return [(k, changes.get(k.removeprefix("x-auth-"), v)) for k, v in headers]


async def _send_raw(
    app: Any, headers: RawHeaders, *, method: str = "GET", path: str = "/mcp"
) -> tuple[int, bytes]:
    """Send one request as the server would: header bytes untouched, repeats kept."""
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "http",
        "server": ("test", 80),
        "client": ("127.0.0.1", 1),
        "root_path": "",
        "query_string": b"",
        "method": method,
        "path": path,
        "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in headers],
    }
    await app(scope, receive, send)
    body = b"".join(m.get("body", b"") for m in sent)
    return sent[0]["status"], body


def _mcp_app(strategy: TrustGatewayStrategy, seen: list[str | None] | None = None) -> Any:
    async def inner(scope: Any, receive: Any, send: Any) -> None:
        if seen is not None:
            seen.append(current_client_name.get())
        await _asgi_app()(scope, receive, send)

    return BearerAuthMiddleware(inner, strategies=[strategy])


def _rest_app(strategy: TrustGatewayStrategy) -> Any:
    app = FastAPI()
    app.state.auth_strategies = [strategy]

    @app.api_route(
        "/{rest:path}",
        methods=["GET", "GET|X"],
        dependencies=[Depends(require_scope("journal:read"))],
    )
    async def route(rest: str) -> str:
        return "ok"

    return app


def _signed_only() -> TrustGatewayStrategy:
    return TrustGatewayStrategy(gateway_secret=TEST_GATEWAY_SECRET, gateway_require_signature=True)


both_auth_paths = pytest.mark.parametrize(
    ("build_app", "error_key"),
    [pytest.param(_mcp_app, "error", id="mcp"), pytest.param(_rest_app, "detail", id="rest")],
)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("claude_code", id="known"),
        pytest.param("some_new_app", id="not_known_here"),
        pytest.param("7", id="shortest"),
        pytest.param("a" * 32, id="longest"),
        pytest.param(None, id="signer_sends_no_name"),
    ],
)
async def test_signed_client_name_is_carried_unchanged(name: str | None) -> None:
    seen: list[str | None] = []
    headers = _envelope(client=name)
    if name is not None:
        headers.append((_CLIENT_HEADER, name))

    status, _ = await _send_raw(_mcp_app(_signed_only(), seen), headers)

    assert (status, seen) == (200, [name])


@both_auth_paths
@pytest.mark.parametrize(
    ("signed", "received"),
    [
        # Where the value can be signed the signature matches it, so the refusal
        # comes from the check on the header.
        pytest.param(None, [""], id="empty"),
        pytest.param("a" * 33, ["a" * 33], id="too_long"),
        pytest.param("Claude", ["Claude"], id="uppercase"),
        pytest.param("claude-code", ["claude-code"], id="hyphen"),
        pytest.param("claude code", ["claude code"], id="inner_space"),
        pytest.param("claude\n", ["claude\n"], id="trailing_newline"),
        pytest.param("caf\u00e9", ["caf\u00e9"], id="non_ascii_letter"),
        pytest.param("\u00b2", ["\u00b2"], id="non_ascii_digit"),
        pytest.param("a", ["a|b"], id="separator"),
        pytest.param("claude", ["claude", "claude"], id="repeated_same"),
        pytest.param("claude", ["claude", "chatgpt"], id="repeated_first_signed"),
        pytest.param("claude", ["chatgpt", "claude"], id="repeated_last_signed"),
        pytest.param(None, ["", ""], id="repeated_empty"),
    ],
)
async def test_unacceptable_client_name_is_refused(
    build_app: Any, error_key: str, signed: str | None, received: list[str]
) -> None:
    headers = _envelope(client=signed) + [(_CLIENT_HEADER, value) for value in received]

    status, body = await _send_raw(build_app(_signed_only()), headers)

    assert (status, json.loads(body)) == (401, {error_key: _REFUSED})


@both_auth_paths
@pytest.mark.parametrize(
    ("signed", "received"),
    [
        pytest.param(None, "claude", id="added"),
        pytest.param("claude", "chatgpt", id="changed"),
        pytest.param("claude", None, id="removed"),
    ],
)
async def test_client_name_differing_from_the_signed_one_is_refused(
    build_app: Any, error_key: str, signed: str | None, received: str | None
) -> None:
    headers = _envelope(client=signed)
    if received is not None:
        headers.append((_CLIENT_HEADER, received))

    status, body = await _send_raw(build_app(_signed_only()), headers)

    assert (status, json.loads(body)) == (401, {error_key: _REFUSED})


@pytest.mark.parametrize("values", [["claude"], [""], ["Not Valid"], ["claude", "chatgpt"]])
async def test_client_name_is_ignored_when_the_request_is_not_signed(values: list[str]) -> None:
    seen: list[str | None] = []
    strategy = TrustGatewayStrategy(
        gateway_secret=TEST_GATEWAY_SECRET, gateway_require_signature=False
    )
    headers = [("x-auth-user-id", str(TEST_USER_UUID))] + [(_CLIENT_HEADER, v) for v in values]

    status, _ = await _send_raw(_mcp_app(strategy, seen), headers)

    assert (status, seen) == (200, [None])


async def test_client_name_is_read_when_an_optional_signature_is_present() -> None:
    seen: list[str | None] = []
    strategy = TrustGatewayStrategy(
        gateway_secret=TEST_GATEWAY_SECRET, gateway_require_signature=False
    )
    headers = [*_envelope(client="claude"), (_CLIENT_HEADER, "claude")]

    status, _ = await _send_raw(_mcp_app(strategy, seen), headers)

    assert (status, seen) == (200, ["claude"])


@both_auth_paths
@pytest.mark.parametrize(
    "name",
    [
        "x-auth-user-id",
        "x-auth-contract-version",
        "x-auth-scopes",
        "x-auth-timestamp",
        "x-auth-signature",
    ],
)
async def test_repeated_envelope_header_is_refused(
    build_app: Any, error_key: str, name: str
) -> None:
    headers = _envelope()
    headers.append((name, dict(headers)[name]))

    status, body = await _send_raw(build_app(_signed_only()), headers)

    assert (status, json.loads(body)) == (401, {error_key: _REFUSED})


@both_auth_paths
@pytest.mark.parametrize(
    ("changes", "method", "path", "error_type"),
    [
        pytest.param(changes, method, path, error_type, id=name)
        for name, changes, method, path, error_type in [
            ("separator_in_scopes", {"scopes": "a|b"}, "GET", "/mcp", "SignatureError"),
            ("separator_in_timestamp", {"timestamp": "a|b"}, "GET", "/mcp", "SignatureError"),
            ("separator_in_method", {}, "GET|X", "/mcp", "SignatureError"),
            ("separator_in_path", {}, "GET", "/mcp|x", "SignatureError"),
            ("path_not_encodable", {}, "GET", "/mcp\ud800", "SignatureError"),
            ("no_timestamp", {"timestamp": ""}, "GET", "/mcp", "MalformedTimestampError"),
            ("bad_timestamp", {"timestamp": "soon"}, "GET", "/mcp", "MalformedTimestampError"),
            (
                "impossible_date",
                {"timestamp": "2026-02-30T00:00:00Z"},
                "GET",
                "/mcp",
                "MalformedTimestampError",
            ),
            (
                "stale",
                {"timestamp": "2020-01-01T00:00:00Z"},
                "GET",
                "/mcp",
                "StaleSignatureError",
            ),
            (
                "future",
                {"timestamp": "9999-01-01T00:00:00Z"},
                "GET",
                "/mcp",
                "FutureSignatureError",
            ),
            ("empty_signature", {"signature": ""}, "GET", "/mcp", "MismatchedSignatureError"),
            ("wrong_signature", {"signature": "0" * 64}, "GET", "/mcp", "MismatchedSignatureError"),
            (
                "signature_not_ascii",
                {"signature": "\u00e9" * 64},
                "GET",
                "/mcp",
                "MismatchedSignatureError",
            ),
        ]
    ],
)
async def test_every_signature_refusal_is_the_same_401(
    build_app: Any,
    error_key: str,
    changes: dict[str, str],
    method: str,
    path: str,
    error_type: str,
) -> None:
    app = build_app(_signed_only())

    with structlog.testing.capture_logs() as logs:
        status, body = await _send_raw(app, _with(_envelope(), **changes), method=method, path=path)

    assert (status, json.loads(body)) == (401, {error_key: _REFUSED})
    assert [e["error_type"] for e in logs if "error_type" in e] == [error_type]


@pytest.mark.parametrize(
    ("received", "error_type"),
    [
        pytest.param(["Secret-Label"], "InvalidClientNameError", id="malformed"),
        pytest.param([""], "InvalidClientNameError", id="empty"),
        pytest.param(["secret_label", "secret_label"], "RepeatedAuthHeaderError", id="repeated"),
        pytest.param(["secret_label"], "MismatchedSignatureError", id="not_signed"),
    ],
)
async def test_refusal_logs_the_reason_and_not_the_client_name(
    received: list[str], error_type: str
) -> None:
    headers = _envelope() + [(_CLIENT_HEADER, value) for value in received]

    with structlog.testing.capture_logs() as logs:
        await _send_raw(_mcp_app(_signed_only()), headers)

    [refusal] = [e for e in logs if e["event"] == "Gateway signature verification failed"]
    assert refusal["error_type"] == error_type
    assert "secret" not in repr(logs).lower()
