# hermes-provider-venice

[Venice AI](https://docs.venice.ai) model provider plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

Venice has a privacy-first OpenAI-compatible inference API. This package registers a `venice` provider so Hermes can route chat through `https://api.venice.ai/api/v1`.

## Requirements

Hermes Agent 0.22.6 or newer. Older Hermes releases still load the provider and route chat through it, but don't pick up its context windows, cost estimates or per-model capabilities. On those releases, upgrade Hermes or stay on hermes-provider-venice 0.2.1.

## Install

From the [Hermes plugin catalog](https://hermes-agent.nousresearch.com/docs/user-guide/features/plugin-catalog), which installs the commit its maintainers reviewed:

```bash
hermes plugins install venice
```

Or straight from GitHub:

```bash
hermes plugins install veniceai/venice-hermes-plugin#src/hermes_provider_venice
```

To pin a GitHub install, add `--ref` with a full 40-character commit SHA.

Or as a Python package, in the same environment as Hermes:

```bash
# From the latest GitHub main branch:
pip install "git+https://github.com/veniceai/venice-hermes-plugin.git@main"

# Or from this checkout:
pip install .
```

For a reproducible Python package installation, replace `main` with a release tag. The plugin is no longer published to PyPI, where `hermes-provider-venice` stops at 0.2.1.

For Hermes releases without native packaged-provider discovery, or when the package is installed outside Hermes's environment, run the compatibility installer:

```bash
hermes-provider-venice install
```

The package exposes both the current `hermes_agent.plugins` entry point and the dedicated `hermes_agent.model_providers` entry point. Hermes releases with native packaged-provider discovery load it automatically when it is installed in the same Python environment as Hermes. The compatibility command copies the same profile to `$HERMES_HOME/plugins/model-providers/venice`.

To update a catalog or GitHub install, run `hermes plugins update venice`. A catalog install moves to the catalog's current pin. A GitHub install pinned with `--ref` stays on its commit until you reinstall it with `--force --ref <commit>`. For a Python package install, re-run `pip install` with the new release tag, then `hermes-provider-venice install --force` if you used the compatibility installer. Restart Hermes afterwards to load the new version.

Add your API key (create one at [https://venice.ai/settings/api](https://venice.ai/settings/api)). `hermes plugins install` asks for it if it isn't set; otherwise add it yourself:

```bash
# ~/.hermes/.env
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

The live picker fetches `GET /models?type=text` and filters out offline, non-text, and non-tool-capable models. If that fails, these curated fallbacks are used (refreshed 2026-12-02 from the Venice catalog):

| Role                 | Model ID                                                 |
| -------------------- | -------------------------------------------------------- |
| Recommended default  | `zai-org-glm-5-2`                                        |
| GLM 5.3              | `z-ai-glm-5-3`                                           |
| Grok                 | `grok-4-5`                                               |
| Qwen 3.7             | `qwen-3-7-max`, `qwen-3-7-plus`                          |
| DeepSeek V4          | `deepseek-v4-pro`, `deepseek-v4-flash`                   |
| GPT-5.6 (anonymized) | `openai-gpt-56-luna`, `openai-gpt-56-terra`              |
| Claude (anonymized)  | `claude-opus-4-8`, `claude-sonnet-5`                     |
| Gemini               | `gemini-3-5-flash`                                       |
| Uncensored           | `venice-uncensored-1-2`                                  |
| Code                 | `qwen3-coder-480b-a35b-instruct-turbo`, `kimi-k3-1-pro`  |
| Vision               | `qwen3-vl-235b-a22b`                                     |
| Fast / aux           | `deepseek-v4-flash`                                      |

Full catalog: `https://api.venice.ai/api/v1/models?type=text` or [https://docs.venice.ai](https://docs.venice.ai)

## What the profile does

- `auth_type: api_key` via `VENICE_API_KEY`
- Optional `VENICE_BASE_URL` override
- Sets `venice_parameters.include_venice_system_prompt: false` so Hermes's system prompt is not appended to Venice's defaults
- Passes `prompt_cache_key` from the Hermes session id for better cache locality
- Filters the live catalog to online, text, tool-capable models
- Resolves each model's context window from Venice's live catalog
- Estimates the cost of each response from Venice's per-model token prices, which Hermes's generic OpenAI-compatible pricing parser cannot read (Venice publishes per-million rates as `{usd, diem}` objects)
- Uses a model's extended long-context prices for the whole request when the prompt is larger than the model's threshold, as Venice's API spec describes
- Gives Hermes each model's tool, vision and reasoning support, which feeds the model picker's badges and image routing
- Maps Hermes reasoning controls to Venice's recommended disable and model-supported effort parameters, clamping unsupported effort levels and omitting effort entirely for models that reason with a fixed budget
- Automatically detects `e2ee-*` models (and catalog `supportsE2EE` models) and runs full client-side E2EE via `ProviderProfile.create_client()`: verifies `GET /tee/attestation` (32-byte nonce, `verified: true`, model match, TDX debug-bit check), generates a fresh per-request ephemeral secp256k1 keypair, encrypts `user`/`system`/`developer` prompts (ECDH → HKDF-SHA256 → AES-256-GCM), sends `X-Venice-TEE-Client-Pub-Key` / `X-Venice-TEE-Model-Pub-Key` / `X-Venice-TEE-Signing-Algo: ecdsa`, and decrypts both non-streaming and SSE streaming responses

### E2EE limitations & TEE-only plaintext opt-in

Venice E2EE models are text-only and do not support tool/function calling, Venice web search/scraping, or image/file/audio attachments. The plugin explicitly rejects requests with those features (`VeniceE2EEUnsupportedFeatureError`) rather than silently falling back to plaintext. Because E2EE intercepts HTTP traffic through `ProviderProfile.create_client()`, it requires Hermes's default in-process plugin mode (`plugins.isolation: in_process`).

To intentionally use an `e2ee-*` model in TEE-only plaintext mode, configure `~/.hermes/config.yaml`:

```yaml
providers:
  venice:
    e2ee:
      mode: tee-only  # default: auto
      # attestation_ttl_seconds: 300  # set 0 to verify attestation on every request
```

Everything goes through Hermes's documented provider hooks; the plugin doesn't patch Hermes. Hermes has no provider hook yet for the model picker's price column or for the confirmation it shows before switching to an expensive model, so neither uses Venice prices.

## Media plugin (`venice-media`: image & video generation)

This repository also ships a companion media backend plugin (`src/hermes_media_venice`) for Hermes's `image_generate` and `video_generate` tools. Because Hermes routes chat model providers (`kind: model-provider`) and media backends (`kind: backend`) through separate loaders, it is installed as a second plugin:

```bash
# From the Hermes plugin catalog (once listed):
hermes plugins install venice-media
hermes plugins enable venice-media

# Or straight from GitHub:
hermes plugins install veniceai/venice-hermes-plugin#src/hermes_media_venice
hermes plugins enable venice-media
```

Select Venice in `hermes tools` (**Image Generation** and/or **Video Generation** → **Venice AI**), or configure `~/.hermes/config.yaml`:

```yaml
image_gen:
  provider: venice
  model: krea-2-turbo
  venice:
    # safe_mode: true # optional override; omit to follow your API key's safeMode setting

video_gen:
  provider: venice
  model: grok-imagine-1-5-private
```

See [`src/hermes_media_venice/README.md`](src/hermes_media_venice/README.md) for all options (model sizing, single- and multi-image editing, 2× upscaling, async video generation, and privacy/billing disclosures).

## Web search & scraping plugin (`venice-search`)

This repository also ships a companion web-search and page-extraction backend plugin (`src/hermes_venice_search`) for Hermes's `web_search` and `web_extract` tools, backed by Venice's `POST /augment/search` and `POST /augment/scrape` endpoints:

```bash
# From the Hermes plugin catalog (once listed):
hermes plugins install venice-search
hermes plugins enable venice-search

# Or straight from GitHub:
hermes plugins install veniceai/venice-hermes-plugin#src/hermes_venice_search
hermes plugins enable venice-search
```

Select **Venice AI** in `hermes tools` → **Web Search & Extract**, or configure `~/.hermes/config.yaml`:

```yaml
web:
  backend: venice
  venice:
    search_provider: exa # exa (default, ZDR), brave (ZDR), or google (anonymized)
```

See [`src/hermes_venice_search/README.md`](src/hermes_venice_search/README.md) for per-capability configuration (`web.search_backend` / `web.extract_backend`), upstream provider trade-offs, shared cache notes, and privacy/billing disclosures.

## Privacy and network access

- Hermes sends your prompts, tool definitions, tool results and `VENICE_API_KEY` to `api.venice.ai`, or to `VENICE_BASE_URL` if you set it. For `e2ee-*` models in default `auto` mode, `user`/`system`/`developer` prompts are encrypted client-side before leaving Hermes, and the plugin calls `GET /tee/attestation` (cached in memory for 5 minutes by default, HTTPS/loopback only) to verify the enclave and obtain its secp256k1 public key.
- Venice's catalog marks each model as `private` or `anonymized`. Venice passes requests for anonymized models, such as the Claude, GPT and Gemini models, on to the company that serves them. See the [Venice documentation](https://docs.venice.ai) for details.
- The chat plugin downloads Venice's model catalog (`GET /models?type=text`) with your key when Hermes lists models or looks up a context window. It also downloads it when Hermes sends a request and the cached copy is missing or more than five minutes old; that download runs on a short-lived background thread so the request doesn't wait.
- The media plugin (`venice-media`) sends image/video prompts, optional source/reference images, and `VENICE_API_KEY` to `api.venice.ai` (or `VENICE_BASE_URL`), spends Venice credits per generation/edit/upscale/video job with no separate approval prompt, downloads Venice's image/edit/video catalogs (`GET /models?type=image`, `type=inpaint`, `type=video`) with a 5-minute in-memory cache, downloads completed private video outputs from pre-signed `download_url` links without sending `VENICE_API_KEY` (then revokes them via `DELETE`), validates local edit source paths against Hermes's file-safety guard, and writes generated outputs to `$HERMES_HOME/cache/generated/images/` and `$HERMES_HOME/cache/generated/videos/`.
- The web search plugin (`venice-search`) sends search queries, scrape target URLs, and `VENICE_API_KEY` to `api.venice.ai` (or `VENICE_BASE_URL`), spending Venice credits per search or scrape with no separate approval prompt. `exa` (default) and `brave` use Zero Data Retention; `google` proxies anonymized queries through Venice. It writes no files and starts no background threads.
- All three plugins keep catalogs in memory only (when used), read keys through Hermes's profile-aware credential helpers, send credentials only over HTTPS or to a loopback address, route HTTP requests through Hermes's credentialed URL helper (which uses your system TLS trust store and strips credentials on cross-origin redirects, or refuses redirects outside Hermes), and collect no telemetry. The separate `hermes-provider-venice` command, available only in the Python package, copies the plugins into `$HERMES_HOME`.

## Develop

See [`DEVELOPMENT.md`](DEVELOPMENT.md) for setup, checks, local Hermes integration, and live API testing.

Contributions are described in [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Uninstall

```bash
# Installed with hermes plugins install:
hermes plugins remove venice

# Installed with the compatibility installer:
rm -rf ~/.hermes/plugins/model-providers/venice
# optionally: uv tool uninstall hermes-provider-venice
```
