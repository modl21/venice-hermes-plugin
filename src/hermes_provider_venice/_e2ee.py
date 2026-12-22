"""Venice AI E2EE (End-to-End Encrypted) inference support.

Implements Venice's client-side E2EE protocol for ``e2ee-*`` models:

1. Automatic detection of ``e2ee-*`` models (and catalog ``supportsE2EE``).
2. TEE attestation fetch & verification (``GET {base_url}/tee/attestation``)
   with 32-byte client nonce freshness, server verification check, TDX debug
   mode rejection (when an Intel TDX quote is present), and public key
   extraction + format validation.
3. Per-request ephemeral secp256k1 keypair generation.
4. Prompt encryption for ``user`` and ``system`` (and ``developer``) role
   messages using ECDH (secp256k1) -> HKDF-SHA256 (``info=b"ecdsa_encryption"``)
   -> AES-256-GCM, formatted as ``hex(eph_pub[65] || nonce[12] || ct+tag)``.
5. E2EE request headers per live Venice docs:
   ``X-Venice-TEE-Client-Pub-Key``, ``X-Venice-TEE-Model-Pub-Key``, and
   ``X-Venice-TEE-Signing-Algo: ecdsa``.
6. Response decryption for both non-streaming JSON completions and SSE
   streaming chunks (``content``, ``reasoning_content``, ``reasoning``).
7. Explicit rejection of E2EE-incompatible features (tool calling, web search,
   multimodal image/file/audio content) rather than silently falling back to
   plaintext.
8. Explicit opt-in configuration for intentional TEE-only plaintext mode.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Live Venice E2EE protocol headers:
# https://docs.venice.ai/guides/features/tee-e2ee-models
HEADER_CLIENT_PUB_KEY = "X-Venice-TEE-Client-Pub-Key"
HEADER_MODEL_PUB_KEY = "X-Venice-TEE-Model-Pub-Key"
HEADER_SIGNING_ALGO = "X-Venice-TEE-Signing-Algo"
SIGNING_ALGO = "ecdsa"

_HKDF_INFO = b"ecdsa_encryption"
_NONCE_BYTES = 32
_GCM_NONCE_BYTES = 12
_UNCOMPRESSED_PUBKEY_BYTES = 65
_GCM_TAG_BYTES = 16
# Minimum valid ciphertext envelope:
# ephemeral_pub (65) + nonce (12) + GCM tag (16) = 93 bytes = 186 hex chars.
_MIN_ENVELOPE_BYTES = _UNCOMPRESSED_PUBKEY_BYTES + _GCM_NONCE_BYTES + _GCM_TAG_BYTES
_MIN_ENVELOPE_HEX = _MIN_ENVELOPE_BYTES * 2
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

_ENCRYPT_ROLES = frozenset({"user", "system", "developer"})
_DECRYPT_FIELDS = ("content", "reasoning_content", "reasoning")

_ATTESTATION_TTL_SECONDS = 300.0
_ATTESTATION_TIMEOUT_SECONDS = 30.0
_MAX_ATTESTATION_BYTES = 4 * 1024 * 1024
# Intel TDX Quote v4: 48-byte header + TD report body (584 bytes);
# td_attributes is an 8-byte little-endian bitmask at offset 120 in the body
# (total offset 48 + 120 = 168). Bit 0 is DEBUG.
_TDX_HEADER_BYTES = 48
_TDX_BODY_TD_ATTRIBUTES_OFFSET = 120
_TDX_TD_ATTRIBUTES_OFFSET = _TDX_HEADER_BYTES + _TDX_BODY_TD_ATTRIBUTES_OFFSET
_TDX_TD_ATTRIBUTES_END = _TDX_TD_ATTRIBUTES_OFFSET + 8

_E2EE_MODES = frozenset({"auto", "tee-only"})


class VeniceE2EEError(RuntimeError):
    """Base error for Venice E2EE failures."""


class VeniceE2EEUnsupportedFeatureError(VeniceE2EEError):
    """Raised when a request uses a feature incompatible with Venice E2EE."""


class VeniceE2EEAttestationError(VeniceE2EEError):
    """Raised when TEE attestation fetch or verification fails."""


class VeniceE2EEDecryptionError(VeniceE2EEError):
    """Raised when an E2EE response payload cannot be decrypted."""


@dataclass(frozen=True)
class AttestationResult:
    """Verified Venice TEE attestation bound to a model's E2EE public key."""

    model: str
    model_public_key: str  # 130-char uncompressed hex starting with "04"
    signing_address: str | None
    tee_provider: str | None
    nonce: str
    verified_at: float  # time.monotonic()


_attestation_lock = threading.Lock()
_attestation_cache: dict[tuple[str, str], AttestationResult] = {}


def clear_attestation_cache() -> None:
    """Drop all cached TEE attestation results."""
    with _attestation_lock:
        _attestation_cache.clear()


def bare_model_id(model: str | None) -> str:
    """Strip any leading ``vendor/`` prefix from *model*."""
    if not isinstance(model, str):
        return ""
    stripped = model.strip()
    return stripped.split("/", 1)[-1] if "/" in stripped else stripped


def is_e2ee_model(
    model: str | None,
    metadata: Mapping[str, Any] | None = None,
) -> bool:
    """Return ``True`` when *model* is a Venice E2EE model.

    Detects models whose bare ID starts with ``e2ee-`` (case-insensitive) or
    whose catalog metadata advertises ``capabilities.supportsE2EE == True``.
    """
    bare = bare_model_id(model).lower()
    if bare.startswith("e2ee-"):
        return True
    capabilities = (metadata or {}).get("capabilities")
    if isinstance(capabilities, Mapping) and capabilities.get("supportsE2EE") is True:
        return True
    return False


def _can_send_credentials(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme == "https":
        return True
    if parsed.scheme != "http":
        return False
    hostname = (parsed.hostname or "").lower()
    return (
        hostname in ("localhost", "::1")
        or hostname.endswith(".localhost")
        or hostname.startswith("127.")
    )


def _normalize_e2ee_mode(value: Any) -> str:
    """Normalize a configured E2EE mode to ``'auto'`` or ``'tee-only'``."""
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "auto" if value else "tee-only"
    text = str(value).strip().lower().replace("_", "-")
    if text in ("", "auto", "e2ee", "strict", "true", "on", "enabled"):
        return "auto"
    if text in ("tee-only", "tee", "plaintext", "off", "false", "disabled"):
        return "tee-only"
    logger.warning(
        "Unrecognised Venice E2EE mode %r; defaulting to 'auto' (full E2EE)",
        value,
    )
    return "auto"


def _parse_attestation_ttl(value: Any) -> float:
    """Parse ``attestation_ttl_seconds`` safely, rejecting bool/NaN/inf/negative."""
    if isinstance(value, bool):
        return _ATTESTATION_TTL_SECONDS
    try:
        ttl = float(value)
    except (TypeError, ValueError):
        return _ATTESTATION_TTL_SECONDS
    if not math.isfinite(ttl) or ttl < 0:
        return _ATTESTATION_TTL_SECONDS
    return ttl


def load_e2ee_config() -> dict[str, Any]:
    """Read Venice E2EE settings from Hermes ``config.yaml`` (no ``os.environ``).

    Looks up ``providers.venice.e2ee`` (preferred), ``venice.e2ee`` (fallback),
    ``providers.venice.e2ee_mode`` / ``venice.e2ee_mode``, and
    ``plugins.venice`` (when written by Hermes's plugin ``config_schema``).

    Supported keys:
    * ``mode``: ``"auto"`` (default — full client-side E2EE for ``e2ee-*``
      models) or ``"tee-only"`` (explicit opt-in to TEE-only plaintext mode).
    * ``tee_only_plaintext``: boolean shorthand; ``True`` selects ``"tee-only"``.
    * ``attestation_ttl_seconds``: non-negative finite float TTL for caching
      verified attestation per ``(base_url, model)`` (default 300 s; ``0``
      disables cache).
    """
    try:
        from hermes_cli.config import load_config
    except ImportError:
        return {"mode": "auto", "attestation_ttl_seconds": _ATTESTATION_TTL_SECONDS}
    try:
        cfg = load_config()
    except Exception as exc:
        logger.debug("Could not load Hermes config for Venice E2EE: %s", exc)
        return {"mode": "auto", "attestation_ttl_seconds": _ATTESTATION_TTL_SECONDS}
    if not isinstance(cfg, Mapping):
        return {"mode": "auto", "attestation_ttl_seconds": _ATTESTATION_TTL_SECONDS}

    providers_cfg = cfg.get("providers")
    venice_provider_cfg = (
        providers_cfg.get("venice") if isinstance(providers_cfg, Mapping) else None
    )
    top_venice_cfg = cfg.get("venice")
    plugins_cfg = cfg.get("plugins")
    plugin_venice_cfg = (
        plugins_cfg.get("venice") if isinstance(plugins_cfg, Mapping) else None
    )

    section: Mapping[str, Any] = {}
    mode_raw: Any = None
    for candidate in (venice_provider_cfg, top_venice_cfg):
        if not isinstance(candidate, Mapping):
            continue
        e2ee_val = candidate.get("e2ee")
        if isinstance(e2ee_val, Mapping):
            if e2ee_val:
                section = e2ee_val
                break
            if "e2ee_mode" in candidate and candidate.get("e2ee_mode") is not None:
                mode_raw = candidate.get("e2ee_mode")
                break
            continue
        if e2ee_val is not None:
            mode_raw = e2ee_val
            break
        if "e2ee_mode" in candidate and candidate.get("e2ee_mode") is not None:
            mode_raw = candidate.get("e2ee_mode")
            break

    if not section and mode_raw is None and isinstance(plugin_venice_cfg, Mapping):
        if (
            isinstance(plugin_venice_cfg.get("e2ee"), Mapping)
            and plugin_venice_cfg["e2ee"]
        ):
            section = plugin_venice_cfg["e2ee"]
        elif any(
            k in plugin_venice_cfg
            for k in ("mode", "tee_only_plaintext", "attestation_ttl_seconds")
        ):
            section = plugin_venice_cfg

    if section:
        if section.get("tee_only_plaintext") is True:
            mode = "tee-only"
        else:
            mode = _normalize_e2ee_mode(section.get("mode"))
        ttl_raw = section.get("attestation_ttl_seconds", _ATTESTATION_TTL_SECONDS)
    else:
        mode = _normalize_e2ee_mode(mode_raw)
        ttl_raw = _ATTESTATION_TTL_SECONDS

    return {"mode": mode, "attestation_ttl_seconds": _parse_attestation_ttl(ttl_raw)}


def is_tee_only_plaintext(config: Mapping[str, Any] | None = None) -> bool:
    """Return ``True`` only when the user explicitly opted into TEE-only plaintext."""
    cfg = config if config is not None else load_e2ee_config()
    if cfg.get("tee_only_plaintext") is True:
        return True
    return _normalize_e2ee_mode(cfg.get("mode")) == "tee-only"


# ── secp256k1 ECIES (ECDH + HKDF-SHA256 + AES-256-GCM) ───────────────────────


def _require_cryptography() -> tuple[Any, Any, Any, Any, Any]:
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    except ImportError as exc:
        raise VeniceE2EEError(
            "The 'cryptography' package is required for Venice E2EE inference. "
            "Install it in Hermes's Python environment or opt into TEE-only "
            "plaintext mode via providers.venice.e2ee.mode: tee-only."
        ) from exc
    return ec, hashes, serialization, AESGCM, HKDF


def normalize_uncompressed_pubkey(pubkey_hex: str) -> str:
    """Validate and normalize a secp256k1 uncompressed public key to 130 hex chars.

    Accepts 128 hex chars (``x || y``) or 130 hex chars (``04 || x || y``), with
    optional ``0x`` prefix, and verifies the point lies on secp256k1.
    """
    if not isinstance(pubkey_hex, str):
        raise ValueError("Public key must be a hex string")
    cleaned = pubkey_hex.strip()
    if cleaned.startswith(("0x", "0X")):
        cleaned = cleaned[2:]
    if len(cleaned) == 128:
        cleaned = "04" + cleaned
    if len(cleaned) != 130 or not cleaned.startswith("04"):
        raise ValueError(
            f"secp256k1 uncompressed public key must be 130 hex chars starting "
            f"with '04' (got {len(cleaned)} chars)"
        )
    if not all(ch in _HEX_CHARS for ch in cleaned):
        raise ValueError("secp256k1 public key contains non-hex characters")

    ec, _hashes, _serialization, _aesgcm, _hkdf = _require_cryptography()
    try:
        ec.EllipticCurvePublicKey.from_encoded_point(
            ec.SECP256K1(), bytes.fromhex(cleaned)
        )
    except ValueError as exc:
        raise ValueError(f"Invalid secp256k1 public key point: {exc}") from exc
    return cleaned.lower()


def validate_client_pubkey(pubkey_hex: str) -> None:
    """Validate client uncompressed secp256k1 public key format (130 hex, ``04``)."""
    if (
        not isinstance(pubkey_hex, str)
        or len(pubkey_hex) != 130
        or not pubkey_hex.startswith("04")
        or not all(ch in _HEX_CHARS for ch in pubkey_hex)
    ):
        raise ValueError(
            "Client pubkey must be 130 hex chars starting with '04' "
            f"(got {len(pubkey_hex) if isinstance(pubkey_hex, str) else type(pubkey_hex).__name__})"
        )


def is_valid_encrypted_hex(value: Any) -> bool:
    """Return ``True`` when *value* looks like a Venice E2EE hex ciphertext envelope."""
    if not isinstance(value, str):
        return False
    if len(value) < _MIN_ENVELOPE_HEX or len(value) % 2 != 0:
        return False
    if not value.startswith("04"):
        return False
    return all(ch in _HEX_CHARS for ch in value)


def generate_ephemeral_keypair() -> tuple[Any, str]:
    """Generate a fresh ephemeral secp256k1 keypair ``(private_key, pubkey_hex)``.

    ``pubkey_hex`` is 130 lowercase hex characters (``04 || x || y``).
    """
    ec, _hashes, serialization, _aesgcm, _hkdf = _require_cryptography()
    private_key = ec.generate_private_key(ec.SECP256K1())
    pub_bytes = private_key.public_key().public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.UncompressedPoint,
    )
    pub_hex = pub_bytes.hex()
    validate_client_pubkey(pub_hex)
    return private_key, pub_hex


def encrypt_message(plaintext: str, model_public_key_hex: str) -> str:
    """Encrypt *plaintext* to *model_public_key_hex* per Venice's E2EE protocol.

    Generates a fresh per-message ephemeral secp256k1 keypair, performs ECDH
    with *model_public_key_hex*, derives a 32-byte AES-GCM key via HKDF-SHA256
    with ``info=b"ecdsa_encryption"``, and returns
    ``(ephemeral_pub_65 || nonce_12 || ciphertext_with_tag).hex()``.
    """
    ec, hashes, serialization, AESGCM, HKDF = _require_cryptography()
    normalized = normalize_uncompressed_pubkey(model_public_key_hex)
    model_pub = ec.EllipticCurvePublicKey.from_encoded_point(
        ec.SECP256K1(), bytes.fromhex(normalized)
    )
    eph_priv = ec.generate_private_key(ec.SECP256K1())
    shared_secret = eph_priv.exchange(ec.ECDH(), model_pub)
    aes_key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=_HKDF_INFO,
    ).derive(shared_secret)
    nonce = secrets.token_bytes(_GCM_NONCE_BYTES)
    ciphertext = AESGCM(aes_key).encrypt(nonce, plaintext.encode("utf-8"), None)
    eph_pub_bytes = eph_priv.public_key().public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.UncompressedPoint,
    )
    return (eph_pub_bytes + nonce + ciphertext).hex()


def decrypt_message(ciphertext_hex: str, client_private_key: Any) -> str:
    """Decrypt a Venice E2EE hex ciphertext envelope using *client_private_key*."""
    ec, hashes, _serialization, AESGCM, HKDF = _require_cryptography()
    cleaned = ciphertext_hex.strip()
    if cleaned.startswith(("0x", "0X")):
        cleaned = cleaned[2:]
    try:
        raw = bytes.fromhex(cleaned)
    except ValueError as exc:
        raise VeniceE2EEDecryptionError("Encrypted payload is not valid hex") from exc
    if len(raw) < _MIN_ENVELOPE_BYTES:
        raise VeniceE2EEDecryptionError(
            f"Encrypted payload too short ({len(raw)} bytes; minimum {_MIN_ENVELOPE_BYTES})"
        )
    server_eph_pub_bytes = raw[:_UNCOMPRESSED_PUBKEY_BYTES]
    nonce = raw[
        _UNCOMPRESSED_PUBKEY_BYTES : _UNCOMPRESSED_PUBKEY_BYTES + _GCM_NONCE_BYTES
    ]
    ciphertext = raw[_UNCOMPRESSED_PUBKEY_BYTES + _GCM_NONCE_BYTES :]
    try:
        server_eph_pub = ec.EllipticCurvePublicKey.from_encoded_point(
            ec.SECP256K1(), server_eph_pub_bytes
        )
        shared_secret = client_private_key.exchange(ec.ECDH(), server_eph_pub)
        aes_key = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=_HKDF_INFO,
        ).derive(shared_secret)
        plaintext_bytes = AESGCM(aes_key).decrypt(nonce, ciphertext, None)
        return plaintext_bytes.decode("utf-8")
    except Exception as exc:
        raise VeniceE2EEDecryptionError(
            "Failed to decrypt Venice E2EE response payload"
        ) from exc


# ── TEE Attestation ──────────────────────────────────────────────────────────


def _decode_intel_quote_bytes(quote: Any) -> bytes | None:
    """Decode an ``intel_quote`` field from hex or base64, if present."""
    if isinstance(quote, Mapping):
        quote = quote.get("hex") or quote.get("intel_quote") or quote.get("quote")
    if not isinstance(quote, str) or not quote.strip():
        return None
    raw = quote.strip()
    if raw.startswith(("0x", "0X")):
        raw = raw[2:]
    if len(raw) % 2 == 0 and all(ch in _HEX_CHARS for ch in raw):
        return bytes.fromhex(raw)
    try:
        return base64.b64decode(raw, validate=True)
    except Exception:
        return None


def _check_tdx_debug_mode(attestation: Mapping[str, Any]) -> None:
    """Reject attestations that indicate a TDX debug enclave."""
    # Explicit boolean/flag fields if the API provides them.
    for key in ("debug", "debug_mode", "is_debug"):
        if attestation.get(key) is True:
            raise VeniceE2EEAttestationError(
                f"TEE attestation rejected: enclave reports {key}=true (debug mode)"
            )

    raw_quote = attestation.get("intel_quote") or attestation.get("quote")
    if raw_quote is None or raw_quote == "":
        return

    quote_bytes = _decode_intel_quote_bytes(raw_quote)
    if quote_bytes is None:
        raise VeniceE2EEAttestationError(
            "TEE attestation rejected: intel_quote is present but could not be decoded"
        )
    if len(quote_bytes) < _TDX_TD_ATTRIBUTES_END:
        return

    # Intel TDX quote version 4 or 5 (uint16 LE), TEE type 0x00000081 (TDX).
    # In v4, TD Report 1.0 starts at offset 48 (td_attributes at 48 + 120 = 168).
    # In v5, a 6-byte body header (body_type uint16 + size uint32) precedes the
    # TD Report body, so td_attributes sits at 48 + 6 + 120 = 174.
    version = int.from_bytes(quote_bytes[0:2], "little")
    tee_type = int.from_bytes(quote_bytes[4:8], "little")
    if tee_type != 0x00000081:
        return

    if version == 4:
        attr_offset = _TDX_TD_ATTRIBUTES_OFFSET
    elif version == 5:
        attr_offset = _TDX_TD_ATTRIBUTES_OFFSET + 6
        if len(quote_bytes) < attr_offset + 8:
            return
    else:
        return

    td_attributes = int.from_bytes(
        quote_bytes[attr_offset : attr_offset + 8],
        "little",
    )
    if td_attributes & 1:
        raise VeniceE2EEAttestationError(
            "TEE attestation rejected: Intel TDX quote has DEBUG attribute set"
        )


def verify_attestation_payload(
    attestation: Any,
    *,
    expected_model: str,
    expected_nonce: str,
) -> AttestationResult:
    """Verify a Venice ``GET /tee/attestation`` JSON response.

    Checks:
    1. Response is a JSON object with ``verified is True``.
    2. Returned ``nonce`` matches *expected_nonce* (replay protection).
    3. Returned ``model`` (when present) matches *expected_model* (no silent
       model substitution).
    4. No TDX debug-mode flag or TDX v4 quote DEBUG bit is set.
    5. A valid secp256k1 uncompressed public key is present in ``signing_key``
       or ``signing_public_key``.
    """
    if not isinstance(attestation, Mapping):
        raise VeniceE2EEAttestationError(
            "TEE attestation response is not a JSON object"
        )

    if attestation.get("verified") is not True:
        raise VeniceE2EEAttestationError(
            "TEE attestation verification failed: server returned verified != true"
        )

    returned_nonce = attestation.get("nonce")
    if (
        not isinstance(returned_nonce, str)
        or returned_nonce.lower() != expected_nonce.lower()
    ):
        raise VeniceE2EEAttestationError(
            "TEE attestation nonce mismatch (possible replay or stale attestation)"
        )

    returned_model = attestation.get("model")
    if not isinstance(returned_model, str) or not returned_model.strip():
        raise VeniceE2EEAttestationError(
            f"TEE attestation response missing model binding (expected {expected_model!r})"
        )
    if bare_model_id(returned_model) != bare_model_id(expected_model):
        raise VeniceE2EEAttestationError(
            f"TEE attestation model mismatch: requested {expected_model!r}, "
            f"got {returned_model!r}"
        )

    _check_tdx_debug_mode(attestation)

    raw_pubkey = attestation.get("signing_key") or attestation.get("signing_public_key")
    if not isinstance(raw_pubkey, str) or not raw_pubkey.strip():
        raise VeniceE2EEAttestationError(
            "TEE attestation response did not include a signing_key / signing_public_key"
        )
    try:
        normalized_pubkey = normalize_uncompressed_pubkey(raw_pubkey)
    except ValueError as exc:
        raise VeniceE2EEAttestationError(
            f"Invalid signing public key in TEE attestation: {exc}"
        ) from exc

    signing_address = attestation.get("signing_address")
    tee_provider = attestation.get("tee_provider")
    return AttestationResult(
        model=expected_model,
        model_public_key=normalized_pubkey,
        signing_address=signing_address if isinstance(signing_address, str) else None,
        tee_provider=tee_provider if isinstance(tee_provider, str) else None,
        nonce=expected_nonce,
        verified_at=time.monotonic(),
    )


def fetch_and_verify_attestation(
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    open_url: Callable[[urllib.request.Request, float], Any],
    default_headers: Mapping[str, str] | None = None,
    user_agent: str = "venice-hermes-plugin",
    timeout: float = _ATTESTATION_TIMEOUT_SECONDS,
    ttl_seconds: float = _ATTESTATION_TTL_SECONDS,
    force_refresh: bool = False,
) -> AttestationResult:
    """Fetch and verify ``GET {base_url}/tee/attestation?model=...&nonce=...``.

    Caches verified results in memory per ``(base_url, model)`` for
    *ttl_seconds* (set to ``0`` to always fetch fresh).
    """
    normalized_base = base_url.strip().rstrip("/")
    if not normalized_base:
        raise VeniceE2EEAttestationError(
            "Cannot fetch TEE attestation without base_url"
        )
    if not _can_send_credentials(normalized_base):
        raise VeniceE2EEAttestationError(
            "Refusing to run Venice E2EE attestation over non-HTTPS base URL "
            f"{normalized_base!r}"
        )

    cache_key = (normalized_base, model)
    if not force_refresh and ttl_seconds > 0:
        with _attestation_lock:
            cached = _attestation_cache.get(cache_key)
        if cached is not None and time.monotonic() - cached.verified_at < ttl_seconds:
            return cached

    nonce = secrets.token_hex(_NONCE_BYTES)
    query = urllib.parse.urlencode({"model": model, "nonce": nonce})
    url = f"{normalized_base}/tee/attestation?{query}"
    req = urllib.request.Request(url, method="GET")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Accept", "application/json")
    req.add_header("User-Agent", user_agent)
    for key, value in (default_headers or {}).items():
        req.add_header(key, value)

    try:
        with open_url(req, timeout) as resp:
            raw = resp.read(_MAX_ATTESTATION_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise VeniceE2EEAttestationError(
            f"TEE attestation request failed with HTTP {exc.code} for model {model!r}"
        ) from exc
    except Exception as exc:
        raise VeniceE2EEAttestationError(
            f"TEE attestation request failed for model {model!r}: {exc}"
        ) from exc

    if len(raw) > _MAX_ATTESTATION_BYTES:
        raise VeniceE2EEAttestationError("TEE attestation response exceeded size limit")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise VeniceE2EEAttestationError(
            "TEE attestation response was not valid JSON"
        ) from exc

    result = verify_attestation_payload(
        payload,
        expected_model=model,
        expected_nonce=nonce,
    )
    if ttl_seconds > 0:
        with _attestation_lock:
            _attestation_cache[cache_key] = result
    logger.debug(
        "Venice E2EE attestation verified for %s (provider=%s)",
        model,
        result.tee_provider or "unknown",
    )
    return result


# ── Feature Validation & Message Encryption ──────────────────────────────────


def _is_web_search_enabled(venice_params: Mapping[str, Any]) -> bool:
    val = venice_params.get("enable_web_search")
    if val is True:
        return True
    if isinstance(val, str) and val.strip().lower() not in (
        "",
        "off",
        "false",
        "0",
        "no",
    ):
        return True
    if venice_params.get("enable_web_citations") is True:
        return True
    if venice_params.get("enable_web_scraping") is True:
        return True
    return False


def validate_e2ee_payload(payload: Mapping[str, Any]) -> None:
    """Reject features that Venice E2EE text inference does not support.

    Never silently strips or falls back to plaintext — raises
    :class:`VeniceE2EEUnsupportedFeatureError` with an actionable message
    explaining how to either disable the feature or opt into TEE-only
    plaintext mode.
    """
    hint = (
        " Venice E2EE supports text-only chat without tools, web search, or "
        "image/file attachments. Disable the unsupported feature, switch to a "
        "non-E2EE model, or explicitly set providers.venice.e2ee.mode: tee-only "
        "in ~/.hermes/config.yaml for TEE-only plaintext mode."
    )

    tools = payload.get("tools")
    if isinstance(tools, list) and len(tools) > 0:
        raise VeniceE2EEUnsupportedFeatureError(
            "Tool calling is not supported with Venice E2EE models." + hint
        )
    functions = payload.get("functions")
    if isinstance(functions, list) and len(functions) > 0:
        raise VeniceE2EEUnsupportedFeatureError(
            "Function calling is not supported with Venice E2EE models." + hint
        )
    tool_choice = payload.get("tool_choice")
    if tool_choice not in (None, "none"):
        raise VeniceE2EEUnsupportedFeatureError(
            f"tool_choice={tool_choice!r} is not supported with Venice E2EE models."
            + hint
        )

    venice_params = payload.get("venice_parameters")
    if isinstance(venice_params, Mapping) and _is_web_search_enabled(venice_params):
        raise VeniceE2EEUnsupportedFeatureError(
            "Venice web search / web scraping is not supported with Venice E2EE models."
            + hint
        )

    messages = payload.get("messages")
    if not isinstance(messages, list):
        return

    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role == "tool" or msg.get("tool_calls"):
            raise VeniceE2EEUnsupportedFeatureError(
                f"Message #{idx} uses tool-call history (role={role!r}), which is "
                "not supported with Venice E2EE models." + hint
            )
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, Mapping):
                    raise VeniceE2EEUnsupportedFeatureError(
                        f"Message #{idx} contains unsupported non-text content part."
                        + hint
                    )
                part_type = str(part.get("type") or "").strip().lower()
                if part_type != "text":
                    raise VeniceE2EEUnsupportedFeatureError(
                        f"Message #{idx} contains {part_type or 'non-text'!r} content "
                        "(images, files, and audio are not supported with Venice E2EE)."
                        + hint
                    )


def encrypt_messages_for_e2ee(
    messages: list[dict[str, Any]],
    model_public_key: str,
) -> list[dict[str, Any]]:
    """Return a copy of *messages* with ``user``, ``system``, and ``developer`` content encrypted.

    Text-only multipart content arrays (``[{"type": "text", "text": "..."}]``)
    are flattened to a single UTF-8 string before encryption so the TEE receives
    a valid hex-encrypted string as required by Venice's E2EE protocol.
    """
    encrypted: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            encrypted.append(msg)
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role not in _ENCRYPT_ROLES:
            encrypted.append(dict(msg))
            continue

        content = msg.get("content")
        if isinstance(content, list):
            text_parts = [
                str(part.get("text") or "")
                for part in content
                if isinstance(part, Mapping) and part.get("type") == "text"
            ]
            plaintext = "\n".join(text_parts)
        elif isinstance(content, str):
            plaintext = content
        elif content is None:
            plaintext = ""
        else:
            raise VeniceE2EEUnsupportedFeatureError(
                f"Unsupported message content type {type(content).__name__!r} for E2EE"
            )

        out_msg = dict(msg)
        # Venice requires every user/system message to be encrypted when E2EE
        # headers are present (including empty strings — AES-GCM encrypts b""
        # cleanly into a 93-byte / 186-hex-char envelope).
        out_msg["content"] = encrypt_message(plaintext, model_public_key)
        encrypted.append(out_msg)
    return encrypted


# ── httpx Transport (non-streaming + SSE streaming) ──────────────────────────


def _decrypt_fields_in_place(
    obj: dict[str, Any],
    client_private_key: Any,
    *,
    strict: bool = False,
) -> None:
    """Decrypt E2EE ciphertext fields on a choice ``message`` or ``delta``.

    When *strict* is ``True`` (non-streaming responses), any non-empty string
    in ``content`` / ``reasoning_content`` / ``reasoning`` that is not a valid
    encrypted hex envelope raises :class:`VeniceE2EEDecryptionError` instead of
    silently passing plaintext through.
    """
    for field in _DECRYPT_FIELDS:
        val = obj.get(field)
        if not isinstance(val, str) or not val:
            continue
        if is_valid_encrypted_hex(val):
            obj[field] = decrypt_message(val, client_private_key)
        elif strict:
            raise VeniceE2EEDecryptionError(
                f"Expected E2EE encrypted hex in response field {field!r}, "
                "got unencrypted plaintext"
            )


def build_e2ee_transport(
    *,
    base_url: str,
    api_key: str | None,
    open_url: Callable[[urllib.request.Request, float], Any],
    inner_transport: Any,
    default_headers: Mapping[str, str] | None = None,
    user_agent: str = "venice-hermes-plugin",
    is_e2ee_fn: Callable[[str], bool] | None = None,
    config_fn: Callable[[], Mapping[str, Any]] | None = None,
) -> Any:
    """Build an ``httpx.BaseTransport`` that transparently handles Venice E2EE.

    * Non-chat requests and non-E2EE models pass straight through to
      *inner_transport* untouched.
    * For ``e2ee-*`` models (unless ``mode: tee-only`` is configured):
      1. Validates the request payload (rejecting tools, web search, images/files).
      2. Fetches & verifies TEE attestation (cached per ``(base_url, model)``).
      3. Generates a fresh per-request ephemeral secp256k1 client keypair.
      4. Encrypts ``user``/``system``/``developer`` message contents.
      5. Injects ``X-Venice-TEE-Client-Pub-Key``, ``X-Venice-TEE-Model-Pub-Key``,
         and ``X-Venice-TEE-Signing-Algo: ecdsa``.
      6. Decrypts non-streaming JSON responses and streaming SSE chunks.
    """
    import httpx

    check_e2ee = is_e2ee_fn or is_e2ee_model
    get_config = config_fn or load_e2ee_config

    class _DecryptingByteStream(httpx.SyncByteStream):
        def __init__(
            self,
            chunks: Iterable[bytes],
            upstream: httpx.Response,
            on_close: Callable[[], None] | None = None,
        ) -> None:
            self._chunks = chunks
            self._upstream = upstream
            self._on_close = on_close

        def __iter__(self) -> Iterator[bytes]:
            try:
                yield from self._chunks
            finally:
                self.close()

        def close(self) -> None:
            try:
                self._upstream.close()
            finally:
                if self._on_close is not None:
                    cb = self._on_close
                    self._on_close = None
                    cb()

    class _VeniceE2EETransport(httpx.BaseTransport):
        def __init__(self) -> None:
            self._inner = inner_transport

        def close(self) -> None:
            close_fn = getattr(self._inner, "close", None)
            if callable(close_fn):
                close_fn()

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path.rstrip("/").endswith(
                "/chat/completions"
            ):
                return self._handle_chat(request)
            return self._inner.handle_request(request)

        def _handle_chat(self, request: httpx.Request) -> httpx.Response:
            raw_body = request.read()
            try:
                payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except (UnicodeDecodeError, ValueError):
                return self._inner.handle_request(request)

            if not isinstance(payload, dict):
                return self._inner.handle_request(request)

            model = str(payload.get("model") or "").strip()
            if not check_e2ee(model):
                return self._inner.handle_request(request)

            cfg = get_config()
            if is_tee_only_plaintext(cfg):
                logger.info(
                    "Venice model %s running in intentional TEE-only plaintext mode",
                    model,
                )
                return self._inner.handle_request(request)

            # Fail fast before touching the network if incompatible features are present.
            validate_e2ee_payload(payload)

            # Resolve request-level Authorization header if api_key wasn't pinned.
            req_api_key = api_key
            if not req_api_key:
                auth_header = request.headers.get("authorization", "")
                if auth_header.lower().startswith("bearer "):
                    req_api_key = auth_header[7:].strip() or None

            ttl = _parse_attestation_ttl(
                cfg.get("attestation_ttl_seconds", _ATTESTATION_TTL_SECONDS)
            )
            attestation = fetch_and_verify_attestation(
                base_url=base_url,
                model=model,
                api_key=req_api_key,
                open_url=open_url,
                default_headers=default_headers,
                user_agent=user_agent,
                ttl_seconds=ttl,
            )

            # Fresh ephemeral secp256k1 keypair per request.
            client_priv, client_pub_hex = generate_ephemeral_keypair()

            encrypted_payload = dict(payload)
            messages = payload.get("messages")
            if isinstance(messages, list):
                encrypted_payload["messages"] = encrypt_messages_for_e2ee(
                    messages, attestation.model_public_key
                )

            new_body = json.dumps(encrypted_payload, separators=(",", ":")).encode(
                "utf-8"
            )
            headers = httpx.Headers(request.headers)
            headers[HEADER_CLIENT_PUB_KEY] = client_pub_hex
            headers[HEADER_MODEL_PUB_KEY] = attestation.model_public_key
            headers[HEADER_SIGNING_ALGO] = SIGNING_ALGO
            headers["content-length"] = str(len(new_body))

            upstream_req = httpx.Request(
                method=request.method,
                url=request.url,
                headers=headers,
                content=new_body,
                extensions=request.extensions,
            )
            upstream = self._inner.handle_request(upstream_req)

            # Do not try to decrypt non-2xx API error bodies.
            if upstream.status_code < 200 or upstream.status_code >= 300:
                return upstream

            is_stream = bool(payload.get("stream"))
            if is_stream:
                # Hold client_priv in a mutable cell so we drop the reference
                # as soon as the stream closes.
                key_holder = [client_priv]

                def _clear_key() -> None:
                    key_holder[0] = None

                stream_headers = httpx.Headers(upstream.headers)
                stream_headers.pop("content-encoding", None)
                stream_headers.pop("content-length", None)
                decrypt_stream = _DecryptingByteStream(
                    self._decrypt_sse(upstream.iter_bytes(), key_holder),
                    upstream,
                    on_close=_clear_key,
                )
                return httpx.Response(
                    status_code=upstream.status_code,
                    headers=stream_headers,
                    stream=decrypt_stream,
                    extensions=upstream.extensions,
                    request=request,
                )

            try:
                body = upstream.read()
            finally:
                upstream.close()

            try:
                data = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                fallback_headers = httpx.Headers(upstream.headers)
                fallback_headers.pop("content-encoding", None)
                fallback_headers["content-length"] = str(len(body))
                return httpx.Response(
                    status_code=upstream.status_code,
                    headers=fallback_headers,
                    content=body,
                    extensions=upstream.extensions,
                    request=request,
                )

            if isinstance(data, dict):
                choices = data.get("choices")
                if isinstance(choices, list):
                    for choice in choices:
                        if isinstance(choice, dict) and isinstance(
                            choice.get("message"), dict
                        ):
                            _decrypt_fields_in_place(
                                choice["message"], client_priv, strict=True
                            )

            del client_priv
            out = json.dumps(data, separators=(",", ":")).encode("utf-8")
            new_headers = httpx.Headers(upstream.headers)
            new_headers.pop("content-encoding", None)
            new_headers["content-length"] = str(len(out))
            return httpx.Response(
                status_code=upstream.status_code,
                headers=new_headers,
                content=out,
                extensions=upstream.extensions,
                request=request,
            )

        def _decrypt_sse(
            self, chunks: Iterable[bytes], key_holder: list[Any]
        ) -> Iterator[bytes]:
            def _iter_lines() -> Iterator[tuple[str, str]]:
                pending = b""
                for chunk in chunks:
                    pending += chunk
                    idx = 0
                    n = len(pending)
                    while idx < n:
                        lf = pending.find(b"\n", idx)
                        cr = pending.find(b"\r", idx)
                        if lf == -1 and cr == -1:
                            break
                        if cr != -1 and (lf == -1 or cr < lf):
                            if cr + 1 == n:
                                # Wait for the next chunk in case \r is the first
                                # byte of a split \r\n sequence.
                                break
                            if pending[cr + 1 : cr + 2] == b"\n":
                                raw_line = pending[idx:cr]
                                eol = "\r\n"
                                idx = cr + 2
                            else:
                                raw_line = pending[idx:cr]
                                eol = "\r"
                                idx = cr + 1
                        else:
                            raw_line = pending[idx:lf]
                            eol = "\n"
                            idx = lf + 1
                        yield raw_line.decode("utf-8", errors="replace"), eol
                    pending = pending[idx:]
                if pending:
                    if pending.endswith(b"\r"):
                        yield pending[:-1].decode("utf-8", errors="replace"), "\r"
                    else:
                        yield pending.decode("utf-8", errors="replace"), ""

            event_data_lines: list[str] = []
            event_raw_lines: list[str] = []
            event_eols: list[str] = []
            first_line = True

            def _flush_event() -> Iterator[bytes]:
                nonlocal event_data_lines, event_raw_lines, event_eols
                if not event_data_lines:
                    return
                joined = "\n".join(event_data_lines)
                stripped = joined.lstrip()
                priv = key_holder[0]
                if stripped.startswith("{") and priv is not None:
                    try:
                        data = json.loads(stripped)
                    except ValueError:
                        data = None
                    if isinstance(data, dict):
                        choices = data.get("choices")
                        if isinstance(choices, list):
                            for choice in choices:
                                if isinstance(choice, dict) and isinstance(
                                    choice.get("delta"), dict
                                ):
                                    _decrypt_fields_in_place(choice["delta"], priv)
                        eol = event_eols[-1] if event_eols else "\n"
                        event_data_lines = []
                        event_raw_lines = []
                        event_eols = []
                        yield (
                            "data: " + json.dumps(data, separators=(",", ":")) + eol
                        ).encode("utf-8")
                        return
                for raw_line, eol in zip(event_raw_lines, event_eols, strict=True):
                    yield (raw_line + eol).encode("utf-8")
                event_data_lines = []
                event_raw_lines = []
                event_eols = []

            for line, eol in _iter_lines():
                if first_line:
                    first_line = False
                    if line.startswith("\ufeff"):
                        line = line[1:]
                if line == "":
                    yield from _flush_event()
                    yield eol.encode("utf-8")
                    continue
                if line.startswith("data:"):
                    raw_val = line[5:]
                    val = raw_val[1:] if raw_val.startswith(" ") else raw_val
                    event_data_lines.append(val)
                    event_raw_lines.append(line)
                    event_eols.append(eol)
                    # Fast path: single-line JSON event emits immediately for
                    # real-time streaming even when servers omit blank lines or
                    # flush one event per chunk.
                    if len(event_data_lines) == 1 and val.lstrip().startswith("{"):
                        try:
                            json.loads(val)
                        except ValueError:
                            # Likely a multi-line JSON data event; wait for more
                            # data: lines or event delimiter.
                            pass
                        else:
                            yield from _flush_event()
                    continue
                yield from _flush_event()
                yield (line + eol).encode("utf-8")

            yield from _flush_event()

    return _VeniceE2EETransport()
