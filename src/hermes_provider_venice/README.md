# Venice AI for Hermes Agent

Adds [Venice AI](https://venice.ai) as a model provider in [Hermes Agent](https://github.com/NousResearch/hermes-agent). Venice has a privacy-first, OpenAI-compatible inference API, and this plugin registers a `venice` provider that sends chat requests to `https://api.venice.ai/api/v1`.

Requires Hermes Agent 0.22.6 or newer.

## Install

```bash
hermes plugins install venice
```

If `VENICE_API_KEY` isn't set, Hermes asks for it during the install. Create a key at [venice.ai/settings/api](https://venice.ai/settings/api). To set it yourself, add it to `~/.hermes/.env`:

```bash
VENICE_API_KEY=your-key-here
```

## Use

```bash
hermes -z "hello" --provider venice -m zai-org-glm-5-2
```

Or in `~/.hermes/config.yaml`:

```yaml
model:
  provider: venice
  default: zai-org-glm-5-2
```

To send requests through another endpoint, such as a proxy, set `VENICE_BASE_URL`.

## What it does

- Lists Venice's online, tool-capable text models in the model picker, with a curated fallback list when the catalog can't be fetched.
- Reads each model's context window, token prices, and tool, vision and reasoning support from Venice's live model catalog.
- Estimates the cost of each response from Venice's per-model token prices, including the higher long-context prices some models charge for large prompts.
- Maps Hermes's reasoning settings onto Venice's. Turning reasoning off sends `reasoning.enabled: false`. An effort level is moved to the nearest level the model supports, and left out for models with a fixed reasoning budget.
- Turns off Venice's default system prompt, because Hermes sends its own.
- Sends the Hermes session id as `prompt_cache_key`, so a conversation's requests share a prompt cache.

## End-to-End Encrypted (E2EE) models

Models whose ID starts with `e2ee-` (or that advertise `capabilities.supportsE2EE: true` in Venice's model catalog) automatically use full client-side E2EE per the [Venice TEE & E2EE protocol](https://docs.venice.ai/guides/features/tee-e2ee-models):

1. Fetches and verifies TEE attestation from `GET /tee/attestation?model=<id>&nonce=<32-byte-hex>`, checking `verified: true`, exact nonce match, model ID match, non-debug Intel TDX quote attributes, and a valid secp256k1 `signing_key`. Verified attestations are cached in memory per `(base_url, model)` for 5 minutes (configurable; cleared by `/model --refresh`).
2. Generates a fresh ephemeral secp256k1 keypair for every request.
3. Encrypts `user`, `system`, and `developer` message contents client-side using ECDH (secp256k1) → HKDF-SHA256 (`info="ecdsa_encryption"`) → AES-256-GCM before sending.
4. Sends `X-Venice-TEE-Client-Pub-Key`, `X-Venice-TEE-Model-Pub-Key`, and `X-Venice-TEE-Signing-Algo: ecdsa`.
5. Decrypts non-streaming JSON responses and streaming SSE chunks (`content`, `reasoning_content`, `reasoning`) in-process using the request's ephemeral private key.

### E2EE limitations

- **Text-only:** Venice E2EE models do not support tool/function calling, Venice web search/scraping (`venice_parameters.enable_web_search`, `enable_web_citations`, `enable_web_scraping`), or multimodal content (images, files, audio). Requests containing any of these fail explicitly with `VeniceE2EEUnsupportedFeatureError` rather than silently falling back to plaintext.
- **In-process plugin isolation:** Because E2EE wraps the OpenAI HTTP transport via `ProviderProfile.create_client()`, it runs in Hermes's default `in_process` plugin mode (not `plugins.isolation: host`).
- **Attestation scope:** The plugin verifies Venice's `/tee/attestation` response (server-side `verified: true`, 32-byte client nonce freshness, model binding, TDX v4 `DEBUG` bit off, and valid secp256k1 key), and does not perform out-of-band Intel DCAP/PCCS or NVIDIA NRAS network verification.

### Intentional TEE-only plaintext mode

If you intentionally want to send plaintext prompts to an `e2ee-*` model inside the TEE (for example, to use tool calling without client-side encryption), opt in explicitly in `~/.hermes/config.yaml`:

```yaml
providers:
  venice:
    e2ee:
      mode: tee-only  # default: auto
      # attestation_ttl_seconds: 300  # set 0 to re-attest on every request
```

## Privacy and network access

- Hermes sends your prompts, tool definitions, tool results and `VENICE_API_KEY` to `api.venice.ai`, or to `VENICE_BASE_URL` if you set it. For `e2ee-*` models in default `auto` mode, `user`, `system`, and `developer` message contents are encrypted client-side before leaving Hermes so Venice relays only ciphertext.
- For `e2ee-*` models in default `auto` mode, the plugin also calls `GET /tee/attestation?model=...&nonce=...` with your key (over HTTPS or loopback only, via Hermes's credentialed HTTP helper) to verify TEE attestation and obtain the model's secp256k1 public key; verified attestations are cached in memory only (default 5 minutes).
- Venice's catalog marks each model as `private` or `anonymized`. Venice passes requests for anonymized models, such as the Claude, GPT and Gemini models, on to the company that serves them. See the [Venice documentation](https://docs.venice.ai) for details.
- The plugin itself downloads Venice's model catalog (`GET /models?type=text`) with your key when Hermes lists models or looks up a context window. It also downloads it when Hermes sends a request and the cached copy is missing or more than five minutes old; that download runs on a short-lived background thread so the request doesn't wait.
- The catalog is kept in memory only. The key is sent only over HTTPS or to a loopback address; catalog requests go through Hermes's credentialed HTTP helper, which uses your system TLS trust store and strips credentials on cross-origin redirects (or refuses redirects when run outside Hermes).
- The plugin collects no telemetry and doesn't read or write files.

## Uninstall

```bash
hermes plugins remove venice
```
