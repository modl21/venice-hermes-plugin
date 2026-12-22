from __future__ import annotations

import base64
import importlib
import json
import secrets
import sys
import types
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from hermes_provider_venice import _e2ee


# ── Helpers for simulating the Venice TEE enclave ────────────────────────────


def _make_secp256k1_keypair() -> tuple[ec.EllipticCurvePrivateKey, str]:
    priv = ec.generate_private_key(ec.SECP256K1())
    pub_bytes = priv.public_key().public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.UncompressedPoint,
    )
    return priv, pub_bytes.hex()


def _enclave_decrypt(
    ciphertext_hex: str, model_priv: ec.EllipticCurvePrivateKey
) -> str:
    return _e2ee.decrypt_message(ciphertext_hex, model_priv)


def _enclave_encrypt(plaintext: str, client_pub_hex: str) -> str:
    return _e2ee.encrypt_message(plaintext, client_pub_hex)


def _make_tdx_v4_quote(*, debug: bool) -> bytes:
    """Build a minimal synthetic Intel TDX v4 quote with td_attributes bit 0 toggled."""
    buf = bytearray(48 + 584)
    buf[0:2] = (4).to_bytes(2, "little")  # version = 4
    buf[4:8] = (0x00000081).to_bytes(4, "little")  # tee_type = TDX
    td_attributes = 1 if debug else 0
    buf[48 + 120 : 48 + 128] = td_attributes.to_bytes(8, "little")
    return bytes(buf)


def _make_tdx_v5_quote(*, debug: bool) -> bytes:
    """Build a minimal synthetic Intel TDX v5 quote (6-byte body header + TD report)."""
    buf = bytearray(48 + 6 + 584)
    buf[0:2] = (5).to_bytes(2, "little")  # version = 5
    buf[4:8] = (0x00000081).to_bytes(4, "little")  # tee_type = TDX
    td_attributes = 1 if debug else 0
    buf[48 + 6 + 120 : 48 + 6 + 128] = td_attributes.to_bytes(8, "little")
    return bytes(buf)


class _UrlResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> _UrlResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]


class _FakeAttestationOpener:
    """Mock GET /tee/attestation endpoint."""

    def __init__(
        self,
        model_pub_hex: str,
        *,
        verified: bool = True,
        override_nonce: str | None = None,
        override_model: str | None = None,
        intel_quote: str | None = None,
        debug_flag: bool | None = None,
        error: Exception | None = None,
    ) -> None:
        self.model_pub_hex = model_pub_hex
        self.verified = verified
        self.override_nonce = override_nonce
        self.override_model = override_model
        self.intel_quote = intel_quote
        self.debug_flag = debug_flag
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def __call__(self, req: urllib.request.Request, timeout: float) -> _UrlResponse:
        parsed = urllib.parse.urlparse(req.full_url)
        qs = urllib.parse.parse_qs(parsed.query)
        model = (qs.get("model") or [""])[0]
        nonce = (qs.get("nonce") or [""])[0]
        self.calls.append(
            {
                "url": req.full_url,
                "path": parsed.path,
                "model": model,
                "nonce": nonce,
                "authorization": req.get_header("Authorization"),
                "timeout": timeout,
            }
        )
        if self.error is not None:
            raise self.error
        payload: dict[str, Any] = {
            "verified": self.verified,
            "nonce": self.override_nonce if self.override_nonce is not None else nonce,
            "model": self.override_model if self.override_model is not None else model,
            "tee_provider": "intel-tdx",
            "signing_key": self.model_pub_hex,
            "signing_address": "0x" + "ab" * 20,
        }
        if self.intel_quote is not None:
            payload["intel_quote"] = self.intel_quote
        if self.debug_flag is not None:
            payload["debug"] = self.debug_flag
        return _UrlResponse(json.dumps(payload).encode("utf-8"))


class _FakeVeniceChatUpstream(httpx.BaseTransport):
    """Mock Venice /chat/completions server supporting plaintext, E2EE JSON, and E2EE SSE."""

    def __init__(
        self,
        model_priv: ec.EllipticCurvePrivateKey,
        *,
        reply_content: str = "hello from tee",
        reply_reasoning: str | None = None,
        stream_chunks: list[tuple[bool, str, str | None]] | None = None,
        status_code: int = 200,
        error_body: dict[str, Any] | None = None,
    ) -> None:
        self.model_priv = model_priv
        self.reply_content = reply_content
        self.reply_reasoning = reply_reasoning
        # Each tuple: (encrypt_flag, content_text, reasoning_text_or_none)
        self.stream_chunks = stream_chunks
        self.status_code = status_code
        self.error_body = error_body
        self.requests: list[dict[str, Any]] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body_bytes = request.read()
        payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
        client_pub = request.headers.get(_e2ee.HEADER_CLIENT_PUB_KEY)
        model_pub = request.headers.get(_e2ee.HEADER_MODEL_PUB_KEY)
        signing_algo = request.headers.get(_e2ee.HEADER_SIGNING_ALGO)

        decrypted_messages: list[dict[str, Any]] = []
        raw_messages = payload.get("messages", [])
        if client_pub:
            for msg in raw_messages:
                if msg.get("role") in ("user", "system", "developer"):
                    pt = _enclave_decrypt(msg["content"], self.model_priv)
                    decrypted_messages.append({"role": msg["role"], "content": pt})
                else:
                    decrypted_messages.append(dict(msg))

        self.requests.append(
            {
                "path": request.url.path,
                "headers": dict(request.headers),
                "payload": payload,
                "decrypted_messages": decrypted_messages,
                "client_pub": client_pub,
                "model_pub": model_pub,
                "signing_algo": signing_algo,
            }
        )

        if self.status_code != 200:
            return httpx.Response(
                self.status_code,
                json=self.error_body or {"error": {"message": "upstream failure"}},
                request=request,
            )

        is_stream = bool(payload.get("stream"))
        if is_stream:
            chunks = self.stream_chunks or [
                (True, self.reply_content, self.reply_reasoning)
            ]
            lines: list[str] = []
            for idx, (enc, text, reasoning) in enumerate(chunks):
                delta: dict[str, Any] = {}
                if text:
                    delta["content"] = (
                        _enclave_encrypt(text, client_pub)
                        if (enc and client_pub)
                        else text
                    )
                if reasoning:
                    delta["reasoning_content"] = (
                        _enclave_encrypt(reasoning, client_pub)
                        if (enc and client_pub)
                        else reasoning
                    )
                chunk_obj = {
                    "id": "chatcmpl-e2ee-stream",
                    "object": "chat.completion.chunk",
                    "created": 1_700_000_000,
                    "model": payload.get("model", "e2ee-qwen3-6-35b-a3b"),
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                if idx == len(chunks) - 1:
                    chunk_obj["choices"][0]["finish_reason"] = "stop"
                lines.append("data: " + json.dumps(chunk_obj) + "\n")
            lines.append("data: [DONE]\n")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=("\n".join(lines) + "\n").encode("utf-8"),
                request=request,
            )

        msg_out: dict[str, Any] = {"role": "assistant"}
        if client_pub:
            msg_out["content"] = _enclave_encrypt(self.reply_content, client_pub)
            if self.reply_reasoning is not None:
                msg_out["reasoning_content"] = _enclave_encrypt(
                    self.reply_reasoning, client_pub
                )
        else:
            msg_out["content"] = self.reply_content
            if self.reply_reasoning is not None:
                msg_out["reasoning_content"] = self.reply_reasoning

        resp_obj = {
            "id": "chatcmpl-e2ee-1",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": payload.get("model", "e2ee-qwen3-6-35b-a3b"),
            "choices": [{"index": 0, "message": msg_out, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json=resp_obj,
            request=request,
        )


@pytest.fixture(autouse=True)
def _reset_attestation_cache():
    _e2ee.clear_attestation_cache()
    yield
    _e2ee.clear_attestation_cache()


# ── Model detection & config tests ───────────────────────────────────────────


@pytest.mark.parametrize(
    ("model", "metadata", "expected"),
    [
        ("e2ee-qwen3-6-35b-a3b", None, True),
        ("E2EE-GLM-5-3-P", None, True),
        ("venice/e2ee-glm-5-3-p", None, True),
        ("zai-org-glm-5-2", None, False),
        ("custom-tee", {"capabilities": {"supportsE2EE": True}}, True),
        ("custom-tee", {"capabilities": {"supportsE2EE": False}}, False),
        (None, None, False),
        ("", None, False),
    ],
)
def test_is_e2ee_model_detection(
    model: str | None, metadata: dict[str, Any] | None, expected: bool
) -> None:
    assert _e2ee.is_e2ee_model(model, metadata) is expected


def test_config_defaults_to_auto_and_supports_tee_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_cfg: dict[str, Any] = {}
    config_mod = types.ModuleType("hermes_cli.config")
    config_mod.load_config = lambda: fake_cfg
    hermes_cli = types.ModuleType("hermes_cli")
    hermes_cli.config = config_mod
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", config_mod)

    assert _e2ee.load_e2ee_config() == {
        "mode": "auto",
        "attestation_ttl_seconds": 300.0,
    }
    assert _e2ee.is_tee_only_plaintext() is False

    fake_cfg["providers"] = {
        "venice": {
            "e2ee": {"mode": "tee-only", "attestation_ttl_seconds": 0},
        }
    }
    cfg = _e2ee.load_e2ee_config()
    assert cfg == {"mode": "tee-only", "attestation_ttl_seconds": 0.0}
    assert _e2ee.is_tee_only_plaintext(cfg) is True

    fake_cfg["providers"] = {"venice": {"e2ee": {"tee_only_plaintext": True}}}
    assert _e2ee.is_tee_only_plaintext() is True


# ── Crypto round-trip tests ──────────────────────────────────────────────────


def test_ephemeral_keypair_and_ecies_round_trip() -> None:
    priv, pub_hex = _e2ee.generate_ephemeral_keypair()
    assert len(pub_hex) == 130
    assert pub_hex.startswith("04")

    # Also accept 128-hex (no 04 prefix) model public keys
    ct_hex = _e2ee.encrypt_message("secret unicode: 🔒 café", pub_hex[2:])
    assert _e2ee.is_valid_encrypted_hex(ct_hex)
    assert _e2ee.decrypt_message(ct_hex, priv) == "secret unicode: 🔒 café"

    # Empty string still produces a valid >=186-hex envelope
    empty_ct = _e2ee.encrypt_message("", pub_hex)
    assert _e2ee.is_valid_encrypted_hex(empty_ct)
    assert _e2ee.decrypt_message(empty_ct, priv) == ""


def test_decrypt_rejects_wrong_key_or_tampered_ciphertext() -> None:
    priv1, pub1 = _e2ee.generate_ephemeral_keypair()
    priv2, _pub2 = _e2ee.generate_ephemeral_keypair()
    ct_hex = _e2ee.encrypt_message("confidential", pub1)

    with pytest.raises(_e2ee.VeniceE2EEDecryptionError):
        _e2ee.decrypt_message(ct_hex, priv2)

    # Flip last hex nibble
    tampered = ct_hex[:-1] + ("0" if ct_hex[-1] != "0" else "1")
    with pytest.raises(_e2ee.VeniceE2EEDecryptionError):
        _e2ee.decrypt_message(tampered, priv1)


def test_hkdf_compatibility_with_reference_derivation() -> None:
    """Verify wire format matches Venice docs: eph_pub(65) || nonce(12) || AES-GCM(ct+tag)."""
    model_priv, model_pub = _make_secp256k1_keypair()
    ct_hex = _e2ee.encrypt_message("test-vector", model_pub)
    raw = bytes.fromhex(ct_hex)
    eph_pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256K1(), raw[:65])
    nonce = raw[65:77]
    ct_and_tag = raw[77:]
    shared = model_priv.exchange(ec.ECDH(), eph_pub)
    key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=b"ecdsa_encryption",
    ).derive(shared)
    assert AESGCM(key).decrypt(nonce, ct_and_tag, None) == b"test-vector"


# ── Attestation verification tests ───────────────────────────────────────────


def test_attestation_fetch_verify_and_cache() -> None:
    _priv, pub_hex = _make_secp256k1_keypair()
    quote_b64 = base64.b64encode(_make_tdx_v4_quote(debug=False)).decode("ascii")
    opener = _FakeAttestationOpener(pub_hex, intel_quote=quote_b64)

    res1 = _e2ee.fetch_and_verify_attestation(
        base_url="https://api.venice.ai/api/v1",
        model="e2ee-qwen3-6-35b-a3b",
        api_key="sk-test",
        open_url=opener,
    )
    assert res1.model_public_key == pub_hex
    assert len(opener.calls) == 1
    assert opener.calls[0]["path"] == "/api/v1/tee/attestation"
    assert len(opener.calls[0]["nonce"]) == 64  # 32 bytes hex
    assert opener.calls[0]["authorization"] == "Bearer sk-test"

    # Cached hit does not re-fetch
    res2 = _e2ee.fetch_and_verify_attestation(
        base_url="https://api.venice.ai/api/v1",
        model="e2ee-qwen3-6-35b-a3b",
        api_key="sk-test",
        open_url=opener,
    )
    assert res2 is res1
    assert len(opener.calls) == 1


def test_attestation_rejects_unverified_nonce_mismatch_model_mismatch_and_debug() -> (
    None
):
    _priv, pub_hex = _make_secp256k1_keypair()
    nonce = secrets.token_hex(32)

    with pytest.raises(_e2ee.VeniceE2EEAttestationError, match="verified != true"):
        _e2ee.verify_attestation_payload(
            {"verified": False, "nonce": nonce, "signing_key": pub_hex},
            expected_model="e2ee-glm-5-3-p",
            expected_nonce=nonce,
        )

    with pytest.raises(_e2ee.VeniceE2EEAttestationError, match="nonce mismatch"):
        _e2ee.verify_attestation_payload(
            {"verified": True, "nonce": "00" * 32, "signing_key": pub_hex},
            expected_model="e2ee-glm-5-3-p",
            expected_nonce=nonce,
        )

    with pytest.raises(_e2ee.VeniceE2EEAttestationError, match="model mismatch"):
        _e2ee.verify_attestation_payload(
            {
                "verified": True,
                "nonce": nonce,
                "model": "e2ee-other-model",
                "signing_key": pub_hex,
            },
            expected_model="e2ee-glm-5-3-p",
            expected_nonce=nonce,
        )

    with pytest.raises(_e2ee.VeniceE2EEAttestationError, match="missing model binding"):
        _e2ee.verify_attestation_payload(
            {"verified": True, "nonce": nonce, "signing_key": pub_hex},
            expected_model="e2ee-glm-5-3-p",
            expected_nonce=nonce,
        )

    debug_quote_b64 = base64.b64encode(_make_tdx_v4_quote(debug=True)).decode("ascii")
    with pytest.raises(_e2ee.VeniceE2EEAttestationError, match="DEBUG attribute"):
        _e2ee.verify_attestation_payload(
            {
                "verified": True,
                "nonce": nonce,
                "model": "e2ee-glm-5-3-p",
                "signing_key": pub_hex,
                "intel_quote": debug_quote_b64,
            },
            expected_model="e2ee-glm-5-3-p",
            expected_nonce=nonce,
        )

    debug_v5_b64 = base64.b64encode(_make_tdx_v5_quote(debug=True)).decode("ascii")
    with pytest.raises(_e2ee.VeniceE2EEAttestationError, match="DEBUG attribute"):
        _e2ee.verify_attestation_payload(
            {
                "verified": True,
                "nonce": nonce,
                "model": "e2ee-glm-5-3-p",
                "signing_key": pub_hex,
                "intel_quote": debug_v5_b64,
            },
            expected_model="e2ee-glm-5-3-p",
            expected_nonce=nonce,
        )

    with pytest.raises(_e2ee.VeniceE2EEAttestationError, match="could not be decoded"):
        _e2ee.verify_attestation_payload(
            {
                "verified": True,
                "nonce": nonce,
                "model": "e2ee-glm-5-3-p",
                "signing_key": pub_hex,
                "intel_quote": "!!!not-valid-base64!!!",
            },
            expected_model="e2ee-glm-5-3-p",
            expected_nonce=nonce,
        )

    with pytest.raises(_e2ee.VeniceE2EEAttestationError, match="debug=true"):
        _e2ee.verify_attestation_payload(
            {
                "verified": True,
                "nonce": nonce,
                "model": "e2ee-glm-5-3-p",
                "signing_key": pub_hex,
                "debug": True,
            },
            expected_model="e2ee-glm-5-3-p",
            expected_nonce=nonce,
        )

    with pytest.raises(_e2ee.VeniceE2EEAttestationError, match="signing_key"):
        _e2ee.verify_attestation_payload(
            {"verified": True, "nonce": nonce, "model": "e2ee-glm-5-3-p"},
            expected_model="e2ee-glm-5-3-p",
            expected_nonce=nonce,
        )


def test_attestation_rejects_non_https_remote_base_url() -> None:
    _priv, pub_hex = _make_secp256k1_keypair()
    opener = _FakeAttestationOpener(pub_hex)
    with pytest.raises(_e2ee.VeniceE2EEAttestationError, match="non-HTTPS"):
        _e2ee.fetch_and_verify_attestation(
            base_url="http://api.venice.ai/api/v1",
            model="e2ee-glm-5-3-p",
            api_key="sk-test",
            open_url=opener,
        )
    assert opener.calls == []


# ── Incompatible feature rejection tests ─────────────────────────────────────


@pytest.mark.parametrize(
    ("payload", "expected_match"),
    [
        (
            {
                "model": "e2ee-qwen3-6-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "search"}}],
            },
            "Tool calling",
        ),
        (
            {
                "model": "e2ee-qwen3-6-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tool_choice": "auto",
            },
            "tool_choice",
        ),
        (
            {
                "model": "e2ee-qwen3-6-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "venice_parameters": {"enable_web_search": "on"},
            },
            "web search",
        ),
        (
            {
                "model": "e2ee-qwen3-6-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "venice_parameters": {"enable_web_scraping": True},
            },
            "web search",
        ),
        (
            {
                "model": "e2ee-qwen3-6-35b-a3b",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,AA=="},
                            },
                        ],
                    }
                ],
            },
            "image_url",
        ),
        (
            {
                "model": "e2ee-qwen3-6-35b-a3b",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "file", "file": {"filename": "a.pdf"}}],
                    }
                ],
            },
            "file",
        ),
        (
            {
                "model": "e2ee-qwen3-6-35b-a3b",
                "messages": [
                    {"role": "tool", "tool_call_id": "call_1", "content": "result"}
                ],
            },
            "tool-call history",
        ),
    ],
)
def test_validate_e2ee_payload_rejects_unsupported_features(
    payload: dict[str, Any], expected_match: str
) -> None:
    with pytest.raises(_e2ee.VeniceE2EEUnsupportedFeatureError, match=expected_match):
        _e2ee.validate_e2ee_payload(payload)


# ── Transport & OpenAI SDK integration tests ─────────────────────────────────


def test_transport_non_streaming_encrypts_and_decrypts_with_fresh_keys() -> None:
    model_priv, model_pub = _make_secp256k1_keypair()
    opener = _FakeAttestationOpener(model_pub)
    upstream = _FakeVeniceChatUpstream(
        model_priv,
        reply_content="The answer is 42.",
        reply_reasoning="6 * 7 = 42",
    )
    transport = _e2ee.build_e2ee_transport(
        base_url="https://api.venice.ai/api/v1",
        api_key="sk-test",
        open_url=opener,
        inner_transport=upstream,
        config_fn=lambda: {"mode": "auto", "attestation_ttl_seconds": 300.0},
    )

    with httpx.Client(
        transport=transport, base_url="https://api.venice.ai/api/v1"
    ) as client:
        r1 = client.post(
            "/chat/completions",
            json={
                "model": "e2ee-qwen3-6-35b-a3b",
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "What is 6*7?"},
                    {"role": "assistant", "content": "42"},
                    {"role": "user", "content": [{"type": "text", "text": "Confirm?"}]},
                ],
                "stream": False,
            },
        )
        r2 = client.post(
            "/chat/completions",
            json={
                "model": "e2ee-qwen3-6-35b-a3b",
                "messages": [{"role": "user", "content": "Second turn"}],
                "stream": False,
            },
        )

    assert r1.status_code == 200
    assert r2.status_code == 200
    msg1 = r1.json()["choices"][0]["message"]
    assert msg1["content"] == "The answer is 42."
    assert msg1["reasoning_content"] == "6 * 7 = 42"

    # Verify headers follow live Venice docs
    req1 = upstream.requests[0]
    assert req1["signing_algo"] == "ecdsa"
    assert req1["model_pub"] == model_pub
    assert req1["client_pub"].startswith("04")
    assert len(req1["client_pub"]) == 130

    # Verify ephemeral client key rotates on every request
    req2 = upstream.requests[1]
    assert req2["client_pub"] != req1["client_pub"]

    # Verify plaintext never appeared on the wire for user/system messages
    wire_msgs = req1["payload"]["messages"]
    assert _e2ee.is_valid_encrypted_hex(wire_msgs[0]["content"])
    assert _e2ee.is_valid_encrypted_hex(wire_msgs[1]["content"])
    assert wire_msgs[2]["content"] == "42"  # assistant role left as-is
    assert _e2ee.is_valid_encrypted_hex(wire_msgs[3]["content"])
    assert req1["decrypted_messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is 6*7?"},
        {"role": "assistant", "content": "42"},
        {"role": "user", "content": "Confirm?"},
    ]
    # Attestation was cached across both requests
    assert len(opener.calls) == 1


def test_transport_streaming_decrypts_mixed_encrypted_and_plaintext_chunks() -> None:
    model_priv, model_pub = _make_secp256k1_keypair()
    opener = _FakeAttestationOpener(model_pub)
    upstream = _FakeVeniceChatUpstream(
        model_priv,
        stream_chunks=[
            (False, "[status]", None),
            (True, "Hello, ", "thinking step 1 "),
            (True, "world!", "thinking step 2"),
        ],
    )
    transport = _e2ee.build_e2ee_transport(
        base_url="https://api.venice.ai/api/v1",
        api_key="sk-test",
        open_url=opener,
        inner_transport=upstream,
        config_fn=lambda: {"mode": "auto", "attestation_ttl_seconds": 300.0},
    )

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    with httpx.Client(
        transport=transport, base_url="https://api.venice.ai/api/v1"
    ) as client:
        with client.stream(
            "POST",
            "/chat/completions",
            json={
                "model": "e2ee-glm-5-3-p",
                "messages": [{"role": "user", "content": "Stream please"}],
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            for line in resp.iter_lines():
                if line.startswith("data: {"):
                    delta = json.loads(line[6:])["choices"][0]["delta"]
                    if "content" in delta:
                        content_parts.append(delta["content"])
                    if "reasoning_content" in delta:
                        reasoning_parts.append(delta["reasoning_content"])

    assert content_parts == ["[status]", "Hello, ", "world!"]
    assert reasoning_parts == ["thinking step 1 ", "thinking step 2"]
    assert upstream.requests[0]["decrypted_messages"] == [
        {"role": "user", "content": "Stream please"}
    ]


def test_transport_passes_through_non_e2ee_models_without_attestation() -> None:
    model_priv, model_pub = _make_secp256k1_keypair()
    opener = _FakeAttestationOpener(model_pub)
    upstream = _FakeVeniceChatUpstream(model_priv, reply_content="plain reply")
    transport = _e2ee.build_e2ee_transport(
        base_url="https://api.venice.ai/api/v1",
        api_key="sk-test",
        open_url=opener,
        inner_transport=upstream,
        config_fn=lambda: {"mode": "auto", "attestation_ttl_seconds": 300.0},
    )

    with httpx.Client(
        transport=transport, base_url="https://api.venice.ai/api/v1"
    ) as client:
        resp = client.post(
            "/chat/completions",
            json={
                "model": "zai-org-glm-5-2",
                "messages": [{"role": "user", "content": "plain prompt"}],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
            },
        )

    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "plain reply"
    assert opener.calls == []
    assert upstream.requests[0]["client_pub"] is None
    assert upstream.requests[0]["payload"]["messages"][0]["content"] == "plain prompt"


def test_transport_tee_only_mode_sends_plaintext_intentionally() -> None:
    model_priv, model_pub = _make_secp256k1_keypair()
    opener = _FakeAttestationOpener(model_pub)
    upstream = _FakeVeniceChatUpstream(model_priv, reply_content="tee-only reply")
    transport = _e2ee.build_e2ee_transport(
        base_url="https://api.venice.ai/api/v1",
        api_key="sk-test",
        open_url=opener,
        inner_transport=upstream,
        config_fn=lambda: {"mode": "tee-only", "attestation_ttl_seconds": 300.0},
    )

    with httpx.Client(
        transport=transport, base_url="https://api.venice.ai/api/v1"
    ) as client:
        resp = client.post(
            "/chat/completions",
            json={
                "model": "e2ee-qwen3-6-35b-a3b",
                "messages": [{"role": "user", "content": "tee plaintext"}],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
            },
        )

    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "tee-only reply"
    assert opener.calls == []
    assert upstream.requests[0]["client_pub"] is None
    assert upstream.requests[0]["payload"]["messages"][0]["content"] == "tee plaintext"


def test_transport_rejects_tools_before_network_and_does_not_fallback() -> None:
    model_priv, model_pub = _make_secp256k1_keypair()
    opener = _FakeAttestationOpener(model_pub)
    upstream = _FakeVeniceChatUpstream(model_priv)
    transport = _e2ee.build_e2ee_transport(
        base_url="https://api.venice.ai/api/v1",
        api_key="sk-test",
        open_url=opener,
        inner_transport=upstream,
        config_fn=lambda: {"mode": "auto", "attestation_ttl_seconds": 300.0},
    )

    with httpx.Client(
        transport=transport, base_url="https://api.venice.ai/api/v1"
    ) as client:
        with pytest.raises(_e2ee.VeniceE2EEUnsupportedFeatureError):
            client.post(
                "/chat/completions",
                json={
                    "model": "e2ee-qwen3-6-35b-a3b",
                    "messages": [{"role": "user", "content": "run tool"}],
                    "tools": [{"type": "function", "function": {"name": "bash"}}],
                },
            )

    # Neither attestation nor chat completion was sent
    assert opener.calls == []
    assert upstream.requests == []


def test_transport_attestation_failure_blocks_request() -> None:
    model_priv, model_pub = _make_secp256k1_keypair()
    opener = _FakeAttestationOpener(model_pub, verified=False)
    upstream = _FakeVeniceChatUpstream(model_priv)
    transport = _e2ee.build_e2ee_transport(
        base_url="https://api.venice.ai/api/v1",
        api_key="sk-test",
        open_url=opener,
        inner_transport=upstream,
        config_fn=lambda: {"mode": "auto", "attestation_ttl_seconds": 300.0},
    )

    with httpx.Client(
        transport=transport, base_url="https://api.venice.ai/api/v1"
    ) as client:
        with pytest.raises(_e2ee.VeniceE2EEAttestationError):
            client.post(
                "/chat/completions",
                json={
                    "model": "e2ee-qwen3-6-35b-a3b",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

    assert len(opener.calls) == 1
    assert upstream.requests == []


def test_profile_create_client_end_to_end_with_openai_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise VeniceProfile.create_client() with the real OpenAI SDK over mocked transport."""
    registered: list[Any] = []

    class ProviderProfile:
        def __init__(self, **kwargs: Any) -> None:
            self.default_headers = {}
            self.model_capabilities = {}
            for k, v in kwargs.items():
                setattr(self, k, v)

    providers_mod = types.ModuleType("providers")
    providers_mod.register_provider = registered.append
    base_mod = types.ModuleType("providers.base")
    base_mod.ProviderProfile = ProviderProfile
    monkeypatch.setitem(sys.modules, "providers", providers_mod)
    monkeypatch.setitem(sys.modules, "providers.base", base_mod)

    sys.modules.pop("hermes_provider_venice", None)
    module = importlib.import_module("hermes_provider_venice")

    model_priv, model_pub = _make_secp256k1_keypair()
    opener = _FakeAttestationOpener(model_pub)
    upstream = _FakeVeniceChatUpstream(model_priv, reply_content="sdk decrypted ok")
    monkeypatch.setattr(module, "_open_catalog_request", opener)

    client = module.venice.create_client(
        api_key="sk-sdk-test",
        base_url="https://api.venice.ai/api/v1",
        http_client=httpx.Client(transport=upstream),
    )
    assert client is not None

    completion = client.chat.completions.create(
        model="e2ee-qwen3-6-35b-a3b",
        messages=[{"role": "user", "content": "top secret via openai sdk"}],
        stream=False,
    )
    assert completion.choices[0].message.content == "sdk decrypted ok"
    assert upstream.requests[0]["decrypted_messages"] == [
        {"role": "user", "content": "top secret via openai sdk"}
    ]

    # Streaming via OpenAI SDK
    stream = client.chat.completions.create(
        model="e2ee-qwen3-6-35b-a3b",
        messages=[{"role": "user", "content": "stream via sdk"}],
        stream=True,
    )
    chunks = [c.choices[0].delta.content for c in stream if c.choices[0].delta.content]
    assert "".join(chunks) == "sdk decrypted ok"

    # Non-E2EE model via same client passes through
    plain = client.chat.completions.create(
        model="zai-org-glm-5-2",
        messages=[{"role": "user", "content": "plain via sdk"}],
        stream=False,
    )
    assert plain.choices[0].message.content == "sdk decrypted ok"
    assert upstream.requests[2]["client_pub"] is None

    # Invalidate cache clears attestation cache too
    module.venice.invalidate_catalog_cache()
    client.chat.completions.create(
        model="e2ee-qwen3-6-35b-a3b",
        messages=[{"role": "user", "content": "after invalidate"}],
        stream=False,
    )
    attestation_calls = [
        call for call in opener.calls if call["path"].endswith("/tee/attestation")
    ]
    assert len(attestation_calls) == 2

    sys.modules.pop("hermes_provider_venice", None)


def test_e2ee_models_exposed_in_catalog_with_tools_and_vision_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2EE models are included in fetch_models and report supports_tools=False in E2EE mode."""
    registered: list[Any] = []

    class ProviderProfile:
        def __init__(self, **kwargs: Any) -> None:
            self.default_headers = {}
            self.model_capabilities = {}
            for k, v in kwargs.items():
                setattr(self, k, v)

    providers_mod = types.ModuleType("providers")
    providers_mod.register_provider = registered.append
    base_mod = types.ModuleType("providers.base")
    base_mod.ProviderProfile = ProviderProfile
    monkeypatch.setitem(sys.modules, "providers", providers_mod)
    monkeypatch.setitem(sys.modules, "providers.base", base_mod)

    sys.modules.pop("hermes_provider_venice", None)
    module = importlib.import_module("hermes_provider_venice")

    catalog_bytes = json.dumps(
        {
            "data": [
                {
                    "id": "e2ee-qwen-2-5-7b-p",
                    "type": "text",
                    "model_spec": {
                        "capabilities": {
                            "supportsFunctionCalling": False,
                            "supportsVision": True,
                            "supportsE2EE": True,
                        }
                    },
                },
                {
                    "id": "zai-org-glm-5-2",
                    "type": "text",
                    "model_spec": {
                        "capabilities": {
                            "supportsFunctionCalling": True,
                            "supportsVision": False,
                        }
                    },
                },
            ]
        }
    ).encode("utf-8")
    monkeypatch.setattr(
        module,
        "_open_catalog_request",
        lambda _req, timeout=8.0: _UrlResponse(catalog_bytes),
    )

    models = module.venice.fetch_models(api_key="sk-test")
    assert models == ["e2ee-qwen-2-5-7b-p", "zai-org-glm-5-2"]
    assert (
        module.venice.model_capabilities["e2ee-qwen-2-5-7b-p"]["supports_tools"]
        is False
    )
    assert (
        module.venice.model_capabilities["e2ee-qwen-2-5-7b-p"]["supports_vision"]
        is False
    )
    assert module.venice.model_capabilities["zai-org-glm-5-2"]["supports_tools"] is True

    sys.modules.pop("hermes_provider_venice", None)


def test_config_rejects_bool_inf_nan_ttl_and_reads_plugins_venice_and_empty_dict_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_cfg: dict[str, Any] = {}
    config_mod = types.ModuleType("hermes_cli.config")
    config_mod.load_config = lambda: fake_cfg
    hermes_cli = types.ModuleType("hermes_cli")
    hermes_cli.config = config_mod
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", config_mod)

    # bool / inf / NaN / negative TTL fall back to default 300.0
    for bad_ttl in (True, False, float("inf"), float("-inf"), float("nan"), -5):
        fake_cfg["providers"] = {
            "venice": {"e2ee": {"mode": "auto", "attestation_ttl_seconds": bad_ttl}}
        }
        assert _e2ee.load_e2ee_config()["attestation_ttl_seconds"] == 300.0

    # Empty providers.venice.e2ee {} does not shadow venice.e2ee fallback
    fake_cfg["providers"] = {"venice": {"e2ee": {}}}
    fake_cfg["venice"] = {"e2ee": {"mode": "tee-only", "attestation_ttl_seconds": 12}}
    assert _e2ee.load_e2ee_config() == {
        "mode": "tee-only",
        "attestation_ttl_seconds": 12.0,
    }

    # Hermes plugin config_schema location: plugins.venice
    fake_cfg.clear()
    fake_cfg["plugins"] = {
        "venice": {"mode": "tee-only", "attestation_ttl_seconds": 45}
    }
    assert _e2ee.load_e2ee_config() == {
        "mode": "tee-only",
        "attestation_ttl_seconds": 45.0,
    }


def test_transport_non_streaming_rejects_unencrypted_plaintext_response() -> None:
    model_priv, model_pub = _make_secp256k1_keypair()
    opener = _FakeAttestationOpener(model_pub)

    class _PlaintextDowngradeUpstream(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "id": "chatcmpl-plain",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "unexpected plaintext reply",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
                request=request,
            )

    transport = _e2ee.build_e2ee_transport(
        base_url="https://api.venice.ai/api/v1",
        api_key="sk-test",
        open_url=opener,
        inner_transport=_PlaintextDowngradeUpstream(),
        config_fn=lambda: {"mode": "auto", "attestation_ttl_seconds": 300.0},
    )

    with httpx.Client(
        transport=transport, base_url="https://api.venice.ai/api/v1"
    ) as client:
        with pytest.raises(
            _e2ee.VeniceE2EEDecryptionError, match="unencrypted plaintext"
        ):
            client.post(
                "/chat/completions",
                json={
                    "model": "e2ee-qwen3-6-35b-a3b",
                    "messages": [{"role": "user", "content": "secret"}],
                    "stream": False,
                },
            )


def test_transport_non_streaming_gzip_invalid_json_does_not_double_decompress() -> None:
    import gzip

    _model_priv, model_pub = _make_secp256k1_keypair()
    opener = _FakeAttestationOpener(model_pub)

    class _GzipNonJsonUpstream(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            gz = gzip.compress(b"<html>bad gateway</html>")
            return httpx.Response(
                200,
                headers={
                    "content-type": "text/html",
                    "content-encoding": "gzip",
                    "content-length": str(len(gz)),
                },
                content=gz,
                request=request,
            )

    transport = _e2ee.build_e2ee_transport(
        base_url="https://api.venice.ai/api/v1",
        api_key="sk-test",
        open_url=opener,
        inner_transport=_GzipNonJsonUpstream(),
        config_fn=lambda: {"mode": "auto", "attestation_ttl_seconds": 300.0},
    )

    with httpx.Client(
        transport=transport, base_url="https://api.venice.ai/api/v1"
    ) as client:
        resp = client.post(
            "/chat/completions",
            json={
                "model": "e2ee-qwen3-6-35b-a3b",
                "messages": [{"role": "user", "content": "secret"}],
                "stream": False,
            },
        )
    assert resp.status_code == 200
    assert resp.text == "<html>bad gateway</html>"
    assert "content-encoding" not in resp.headers


def test_transport_streaming_handles_cr_only_split_crlf_bom_and_multiline_data() -> (
    None
):
    model_priv, model_pub = _make_secp256k1_keypair()
    opener = _FakeAttestationOpener(model_pub)

    class _EdgeCaseSSEUpstream(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            client_pub = request.headers[_e2ee.HEADER_CLIENT_PUB_KEY]
            c1 = _enclave_encrypt("first ", client_pub)
            c2 = _enclave_encrypt("second ", client_pub)
            c3 = _enclave_encrypt("third", client_pub)
            ev1 = json.dumps({"choices": [{"index": 0, "delta": {"content": c1}}]})
            ev2 = json.dumps({"choices": [{"index": 0, "delta": {"content": c2}}]})
            ev3_lines = [
                '{"choices": [{"index": 0,',
                '"delta": {"content": ' + json.dumps(c3) + "}}]}",
            ]

            # 1) UTF-8 BOM + split \r\n across chunks
            # 2) standalone \r line ending
            # 3) multi-line data: event (split at JSON whitespace boundary)
            raw_chunks = [
                ("\ufeffdata: " + ev1 + "\r").encode("utf-8"),
                ("\n\r\ndata: " + ev2 + "\r\r").encode("utf-8"),
                ("data: " + ev3_lines[0] + "\n").encode("utf-8"),
                ("data: " + ev3_lines[1] + "\n\n").encode("utf-8"),
                b"data: [DONE]\n\n",
            ]

            class _Stream(httpx.SyncByteStream):
                def __iter__(self):
                    yield from raw_chunks

            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_Stream(),
                request=request,
            )

    transport = _e2ee.build_e2ee_transport(
        base_url="https://api.venice.ai/api/v1",
        api_key="sk-test",
        open_url=opener,
        inner_transport=_EdgeCaseSSEUpstream(),
        config_fn=lambda: {"mode": "auto", "attestation_ttl_seconds": 300.0},
    )

    parts: list[str] = []
    with httpx.Client(
        transport=transport, base_url="https://api.venice.ai/api/v1"
    ) as client:
        with client.stream(
            "POST",
            "/chat/completions",
            json={
                "model": "e2ee-glm-5-3-p",
                "messages": [{"role": "user", "content": "edge stream"}],
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            for line in resp.iter_lines():
                if line.startswith("data: {"):
                    parts.append(json.loads(line[6:])["choices"][0]["delta"]["content"])

    assert "".join(parts) == "first second third"


def test_profile_create_client_default_construction_no_http_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify create_client() default construction without preexisting http_client."""
    registered: list[Any] = []

    class ProviderProfile:
        def __init__(self, **kwargs: Any) -> None:
            self.default_headers = {}
            self.model_capabilities = {}
            for k, v in kwargs.items():
                setattr(self, k, v)

    providers_mod = types.ModuleType("providers")
    providers_mod.register_provider = registered.append
    base_mod = types.ModuleType("providers.base")
    base_mod.ProviderProfile = ProviderProfile
    monkeypatch.setitem(sys.modules, "providers", providers_mod)
    monkeypatch.setitem(sys.modules, "providers.base", base_mod)

    # Simulate Hermes agent.process_bootstrap with an older 1-arg signature
    # and a proxy-mounted client returned by build_keepalive_http_client.
    proxy_transport_hits: list[str] = []

    class _ProxyMountTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            proxy_transport_hits.append(str(request.url))
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-proxy",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "via proxy"},
                            "finish_reason": "stop",
                        }
                    ],
                },
                request=request,
            )

    closed_flags: list[bool] = []

    class _TrackedClient(httpx.Client):
        def close(self) -> None:
            closed_flags.append(True)
            super().close()

    bootstrap_calls: list[str] = []

    def fake_build_keepalive(base_url: str) -> httpx.Client:
        bootstrap_calls.append(base_url)
        return _TrackedClient(
            mounts={"https://": _ProxyMountTransport()},
            timeout=httpx.Timeout(connect=7.0, read=42.0, write=7.0, pool=7.0),
        )

    agent_mod = types.ModuleType("agent")
    bootstrap_mod = types.ModuleType("agent.process_bootstrap")
    bootstrap_mod.build_keepalive_http_client = fake_build_keepalive
    agent_mod.process_bootstrap = bootstrap_mod
    monkeypatch.setitem(sys.modules, "agent", agent_mod)
    monkeypatch.setitem(sys.modules, "agent.process_bootstrap", bootstrap_mod)

    sys.modules.pop("hermes_provider_venice", None)
    module = importlib.import_module("hermes_provider_venice")

    # Omit base_url and http_client — should default base_url to Venice, survive
    # 1-arg build_keepalive_http_client, preserve its timeout & proxy mount, and
    # close the inner client when the OpenAI client closes.
    client = module.venice.create_client(api_key="sk-default-test")
    assert client is not None
    assert str(client.base_url).rstrip("/") == "https://api.venice.ai/api/v1"
    assert bootstrap_calls == ["https://api.venice.ai/api/v1"]
    assert client._client.timeout == httpx.Timeout(
        connect=7.0, read=42.0, write=7.0, pool=7.0
    )

    resp = client.chat.completions.create(
        model="zai-org-glm-5-2",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
    )
    assert resp.choices[0].message.content == "via proxy"
    assert proxy_transport_hits == ["https://api.venice.ai/api/v1/chat/completions"]

    client.close()
    assert closed_flags == [True]

    sys.modules.pop("hermes_provider_venice", None)
