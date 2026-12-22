from __future__ import annotations

import copy
import importlib
import importlib.metadata
import json
import logging
import sys
import tomllib
import types
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


class _Response:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]


@pytest.fixture
def plugin(monkeypatch: pytest.MonkeyPatch):
    """Import the plugin against fake Hermes modules, a fake HTTP opener and a
    thread starter that queues background refreshes instead of running them.

    Set ``response`` to catalog bytes or an exception; ``requests`` records each
    catalog request; ``run_background()`` runs the queued refreshes.
    """
    registered = []

    class ProviderProfile:
        def __init__(self, **kwargs):
            self.default_headers = {}
            self.model_capabilities = {}
            for key, value in kwargs.items():
                setattr(self, key, value)

    providers = types.ModuleType("providers")
    providers.register_provider = registered.append
    base = types.ModuleType("providers.base")
    base.ProviderProfile = ProviderProfile
    monkeypatch.setitem(sys.modules, "providers", providers)
    monkeypatch.setitem(sys.modules, "providers.base", base)

    harness = types.SimpleNamespace(
        registered=registered, requests=[], pending=[], response=None, secret=None
    )

    class UnscopedSecretError(RuntimeError):
        pass

    secret_scope = types.ModuleType("agent.secret_scope")
    secret_scope.UnscopedSecretError = UnscopedSecretError
    secret_scope.get_secret = lambda name, default=None: (
        harness.secret if name == "VENICE_API_KEY" else default
    )
    agent = types.ModuleType("agent")
    agent.secret_scope = secret_scope
    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", secret_scope)

    sys.modules.pop("hermes_provider_venice", None)
    module = importlib.import_module("hermes_provider_venice")
    harness.module = module
    harness.real_open_catalog_request = module._open_catalog_request

    def fake_open_catalog_request(
        req: urllib.request.Request, timeout: float
    ) -> _Response:
        harness.requests.append(
            types.SimpleNamespace(
                url=req.full_url,
                authorization=req.get_header("Authorization"),
                user_agent=req.get_header("User-agent"),
            )
        )
        if harness.response is None:
            raise OSError("no catalog response configured")
        if isinstance(harness.response, BaseException):
            raise harness.response
        return _Response(harness.response)

    class Thread:
        def __init__(self, *, target, name: str, daemon: bool) -> None:
            self.target = target

        def start(self) -> None:
            harness.pending.append(self.target)

    def run_background() -> None:
        while harness.pending:
            harness.pending.pop(0)()

    harness.run_background = run_background
    monkeypatch.setattr(module, "_open_catalog_request", fake_open_catalog_request)
    monkeypatch.setattr(module, "threading", types.SimpleNamespace(Thread=Thread))
    yield harness
    sys.modules.pop("hermes_provider_venice", None)


@pytest.fixture
def clock(plugin, monkeypatch: pytest.MonkeyPatch):
    now = [1_000.0]
    monkeypatch.setattr(
        plugin.module, "time", types.SimpleNamespace(monotonic=lambda: now[0])
    )

    def advance(seconds: float) -> None:
        now[0] += seconds

    return types.SimpleNamespace(advance=advance)


def _catalog(*models: dict[str, Any]) -> bytes:
    return json.dumps({"data": list(models)}).encode()


def _seed(module: Any, *models: dict[str, Any]) -> None:
    """Put a freshly fetched catalog for the default base URL in the cache."""
    module._catalogs[module.venice.base_url] = module._Catalog(
        module._parse_catalog({"data": list(models)}),
        module.time.monotonic(),
        datetime.now(UTC),
    )


_TOOL_MODEL = {
    "id": "tool-model",
    "type": "text",
    "model_spec": {"capabilities": {"supportsFunctionCalling": True}},
}

_EFFORT_MODEL = {
    "id": "effort-model",
    "type": "text",
    "model_spec": {
        "capabilities": {
            "supportsFunctionCalling": True,
            "supportsReasoning": True,
            "supportsReasoningEffort": True,
            "reasoningEffortOptions": ["low", "medium", "high"],
        },
        "availableContextTokens": 262_144,
        # USD per million tokens, as Venice publishes them.
        "pricing": {
            "input": {"usd": 0.7, "diem": 0.7},
            "output": {"usd": 2.8, "diem": 2.8},
            "cache_input": {"usd": 0.35, "diem": 0.35},
        },
    },
}

_FIXED_REASONING_MODEL = {
    "id": "fixed-reasoning-model",
    "type": "text",
    "model_spec": {
        "capabilities": {"supportsReasoning": True, "supportsReasoningEffort": False}
    },
}


def test_profile_registers_on_import_and_via_entry_point(plugin) -> None:
    module = plugin.module

    assert plugin.registered == [module.venice]
    assert module.venice.name == "venice"
    assert module.venice.base_url == "https://api.venice.ai/api/v1"
    assert "api.venice.ai" in module.venice.aliases
    assert module.venice.strict_client is True

    module.register(object())
    assert plugin.registered == [module.venice, module.venice]


def test_extra_body_maps_session(plugin) -> None:
    body = plugin.module.venice.build_extra_body(
        session_id="session-123",
        reasoning_config={"enabled": False},
    )

    assert body == {
        "prompt_cache_key": "session-123",
        "venice_parameters": {
            "include_venice_system_prompt": False,
        },
    }


def test_fetch_models_filters_non_text_and_offline_entries(plugin) -> None:
    module = plugin.module
    plugin.response = _catalog(
        {
            "id": "online-text",
            "type": "text",
            "model_spec": {
                "capabilities": {"supportsFunctionCalling": True},
                "pricing": {
                    "input": {"usd": 1.5},
                    "output": {"usd": 4.0},
                },
            },
            "context_length": 1_000_000,
        },
        {"id": "offline-text", "type": "text", "model_spec": {"offline": True}},
        {
            "id": "no-tools",
            "type": "text",
            "model_spec": {"capabilities": {"supportsFunctionCalling": False}},
        },
        {"id": "image-only", "type": "image"},
        {"id": "implicit-text"},
    )

    assert module.venice.fetch_models(api_key="secret") == ["online-text"]
    assert module._catalogs[module.venice.base_url].models["online-text"] == {
        "capabilities": {"supportsFunctionCalling": True},
        "context_length": 1_000_000,
        "pricing": {
            "prompt": "0.0000015",
            "completion": "0.000004",
        },
    }


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.venice.ai/api/v1",
        "http://localhost:8080/v1",
        "http://127.0.0.1:8080/v1",
        "http://[::1]:8080/v1",
    ],
)
def test_catalog_fetch_sends_key_over_https_and_loopback(plugin, base_url: str) -> None:
    plugin.response = _catalog(_TOOL_MODEL)

    assert plugin.module.venice.fetch_models(api_key="secret", base_url=base_url) == [
        "tool-model"
    ]
    assert plugin.requests[0].authorization == "Bearer secret"


def test_catalog_fetch_sends_plugin_user_agent_and_respects_override(plugin) -> None:
    module = plugin.module
    plugin.response = _catalog(_TOOL_MODEL)

    assert module.venice.fetch_models(api_key="secret") == ["tool-model"]
    assert plugin.requests[0].user_agent == f"venice-hermes-plugin/{module.__version__}"

    module.venice.invalidate_catalog_cache()
    module.venice.default_headers = {"user-agent": "custom-client/2.0"}
    assert module.venice.fetch_models(api_key="secret") == ["tool-model"]
    assert plugin.requests[1].user_agent == "custom-client/2.0"


def test_catalog_fetch_withholds_key_over_plain_http(plugin) -> None:
    plugin.response = _catalog(_TOOL_MODEL)

    assert plugin.module.venice.fetch_models(
        api_key="secret", base_url="http://proxy.example.com/v1"
    ) == ["tool-model"]
    assert plugin.requests[0].url == "http://proxy.example.com/v1/models?type=text"
    assert plugin.requests[0].authorization is None


def test_catalog_fetch_rejects_oversized_response(
    plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin.response = _catalog(_TOOL_MODEL)
    monkeypatch.setattr(plugin.module, "_MAX_CATALOG_BYTES", len(plugin.response) - 1)

    assert plugin.module.venice.fetch_models(api_key="secret") is None


def test_catalog_fetch_uses_hermes_open_credentialed_url(
    plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = plugin.module
    calls: list[tuple[str, float]] = []

    def fake_open_credentialed_url(
        req: urllib.request.Request, *, timeout: float
    ) -> _Response:
        calls.append((req.full_url, timeout))
        return _Response(_catalog(_TOOL_MODEL))

    urllib_security = types.ModuleType("hermes_cli.urllib_security")
    urllib_security.open_credentialed_url = fake_open_credentialed_url
    hermes_cli = types.ModuleType("hermes_cli")
    hermes_cli.urllib_security = urllib_security
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.urllib_security", urllib_security)
    monkeypatch.setattr(
        module, "_open_catalog_request", plugin.real_open_catalog_request
    )

    assert module.venice.fetch_models(api_key="secret", timeout=4.5) == ["tool-model"]
    assert calls == [("https://api.venice.ai/api/v1/models?type=text", 4.5)]


def test_catalog_fetch_fallback_opener_never_follows_redirects(
    plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = plugin.module
    request = urllib.request.Request(
        "https://api.venice.ai/api/v1/models?type=text",
        headers={"Authorization": "Bearer secret"},
    )
    built_handlers: list[Any] = []

    class FakeOpener:
        def open(self, req: urllib.request.Request, timeout: float) -> _Response:
            return _Response(_catalog(_TOOL_MODEL))

    def fake_build_opener(*handlers: Any) -> FakeOpener:
        built_handlers.extend(handlers)
        return FakeOpener()

    monkeypatch.setitem(sys.modules, "hermes_cli", None)
    monkeypatch.setitem(sys.modules, "hermes_cli.urllib_security", None)
    monkeypatch.setattr(module.urllib.request, "build_opener", fake_build_opener)
    monkeypatch.setattr(
        module, "_open_catalog_request", plugin.real_open_catalog_request
    )

    assert module.venice.fetch_models(api_key="secret") == ["tool-model"]
    assert module._NoRedirect in built_handlers
    assert (
        module._NoRedirect().redirect_request(
            request, None, 302, "Found", {}, "https://elsewhere.example/models"
        )
        is None
    )


def test_api_key_comes_from_the_hermes_secret_scope(
    plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin.secret = "scoped-key"
    monkeypatch.setenv("VENICE_API_KEY", "process-env-key")
    plugin.response = _catalog(_TOOL_MODEL)

    assert plugin.module.venice.fetch_models() == ["tool-model"]
    assert plugin.requests[0].authorization == "Bearer scoped-key"


def test_context_window_comes_from_the_live_catalog(plugin) -> None:
    venice = plugin.module.venice
    plugin.secret = "scoped-key"
    plugin.response = _catalog(_EFFORT_MODEL)

    assert venice.live_context_length("effort-model", api_key="hermes-key") == 262_144
    assert venice.live_context_length("vendor/effort-model") == 262_144
    assert venice.live_context_length("unknown-model") is None
    # The key Hermes passes wins, and the catalog is fetched once.
    assert [request.authorization for request in plugin.requests] == [
        "Bearer hermes-key"
    ]


def test_failed_fetch_waits_before_retrying(plugin, clock) -> None:
    venice = plugin.module.venice
    plugin.response = OSError("Venice is unreachable")

    for _ in range(5):
        assert venice.live_context_length("effort-model", api_key="secret") is None
    assert len(plugin.requests) == 1

    clock.advance(plugin.module._CATALOG_RETRY_SECONDS)
    plugin.response = _catalog(_EFFORT_MODEL)
    assert venice.live_context_length("effort-model", api_key="secret") == 262_144
    assert len(plugin.requests) == 2


def test_catalog_fetch_failure_warns_once_until_recovery(
    plugin, clock, caplog: pytest.LogCaptureFixture
) -> None:
    venice = plugin.module.venice
    plugin.response = OSError("certificate verify failed")

    with caplog.at_level(logging.DEBUG, logger=plugin.module.logger.name):
        assert venice.fetch_models(api_key="super-secret-key") is None
        clock.advance(plugin.module._CATALOG_RETRY_SECONDS)
        assert venice.fetch_models(api_key="super-secret-key") is None

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        debugs = [r for r in caplog.records if r.levelno == logging.DEBUG]
        assert len(warnings) == 1
        assert "certificate verify failed" in warnings[0].getMessage()
        assert "super-secret-key" not in warnings[0].getMessage()
        assert len(debugs) == 1

        # Recovery clears the failure flag, so a later outage warns again once.
        clock.advance(plugin.module._CATALOG_RETRY_SECONDS)
        plugin.response = _catalog(_TOOL_MODEL)
        assert venice.fetch_models(api_key="super-secret-key") == ["tool-model"]

        clock.advance(plugin.module._CATALOG_TTL_SECONDS)
        plugin.response = OSError("timed out")
        assert venice.fetch_models(api_key="super-secret-key") == ["tool-model"]
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 2
        assert "timed out" in warnings[1].getMessage()


def test_fetch_models_warns_once_when_catalog_has_no_tool_capable_models(
    plugin, caplog: pytest.LogCaptureFixture
) -> None:
    venice = plugin.module.venice
    plugin.response = _catalog({"id": "plain-openai-proxy-model", "type": "text"})

    with caplog.at_level(logging.WARNING, logger=plugin.module.logger.name):
        assert venice.fetch_models(api_key="secret") is None
        assert venice.fetch_models(api_key="secret") is None
        assert len(caplog.records) == 1
        assert "supportsFunctionCalling=true" in caplog.records[0].getMessage()

        venice.invalidate_catalog_cache()
        plugin.response = _catalog(_TOOL_MODEL)
        assert venice.fetch_models(api_key="secret") == ["tool-model"]

        venice.invalidate_catalog_cache()
        plugin.response = _catalog({"id": "still-no-tools", "type": "text"})
        assert venice.fetch_models(api_key="secret") is None
        assert len(caplog.records) == 2


def test_failure_without_key_does_not_block_a_request_with_one(plugin) -> None:
    venice = plugin.module.venice
    plugin.response = OSError("401 Unauthorized")
    assert venice.fetch_models() is None

    plugin.response = _catalog(_TOOL_MODEL)
    assert venice.fetch_models(api_key="secret") == ["tool-model"]
    assert [request.authorization for request in plugin.requests] == [
        None,
        "Bearer secret",
    ]


def test_last_good_catalog_is_served_while_venice_is_down(plugin, clock) -> None:
    venice = plugin.module.venice
    plugin.response = _catalog(_EFFORT_MODEL)
    assert venice.live_context_length("effort-model") == 262_144

    clock.advance(plugin.module._CATALOG_TTL_SECONDS)
    plugin.response = OSError("Venice is unreachable")
    assert venice.live_context_length("effort-model") == 262_144
    assert len(plugin.requests) == 2


def test_request_hooks_read_the_cache_and_refresh_in_background(plugin) -> None:
    venice = plugin.module.venice
    plugin.response = _catalog(_EFFORT_MODEL)
    reasoning = {"enabled": True, "effort": "xhigh"}

    # Cold cache: nothing is fetched inline, so no effort can be sent yet.
    assert venice.build_api_kwargs_extras(
        model="effort-model", reasoning_config=reasoning
    ) == ({}, {})
    assert plugin.requests == []
    assert len(plugin.pending) == 1

    # Requests made while a refresh is pending do not start another one.
    venice.build_api_kwargs_extras(model="effort-model", reasoning_config=reasoning)
    assert len(plugin.pending) == 1

    plugin.run_background()
    assert venice.build_api_kwargs_extras(
        model="effort-model", reasoning_config=reasoning
    ) == ({}, {"reasoning_effort": "high"})
    assert len(plugin.requests) == 1
    assert plugin.pending == []


def test_reasoning_uses_supported_effort_and_clamps(plugin) -> None:
    module = plugin.module
    _seed(module, _EFFORT_MODEL, _FIXED_REASONING_MODEL)

    assert module.venice.build_api_kwargs_extras(
        model="effort-model",
        reasoning_config={"enabled": True, "effort": "xhigh"},
    ) == ({}, {"reasoning_effort": "high"})
    assert module.venice.build_api_kwargs_extras(
        model="fixed-reasoning-model",
        reasoning_config={"enabled": True, "effort": "high"},
    ) == ({}, {})


def test_reasoning_disable_uses_venice_recommended_shape(plugin) -> None:
    venice = plugin.module.venice

    assert venice.build_api_kwargs_extras(
        model="any-model",
        reasoning_config={"enabled": False, "effort": "high"},
    ) == ({"reasoning": {"enabled": False}}, {})
    assert venice.build_api_kwargs_extras(
        model="any-model",
        reasoning_config={"enabled": True, "effort": "none"},
    ) == ({"reasoning": {"enabled": False}}, {})


def test_effort_options_reflect_the_catalog(plugin) -> None:
    module = plugin.module
    effort = {
        "capabilities": {
            "supportsReasoning": True,
            "supportsReasoningEffort": True,
            "reasoningEffortOptions": ["low", "LOW", "medium", "bogus"],
        }
    }
    fixed = {
        "capabilities": {"supportsReasoning": True, "supportsReasoningEffort": False}
    }

    assert module._effort_options(effort) == ["low", "medium"]
    assert module._effort_options(fixed) == []
    assert module._effort_options(None) == []


def test_catalog_fills_model_capabilities(plugin) -> None:
    venice = plugin.module.venice
    plugin.response = _catalog(
        _EFFORT_MODEL,
        {
            "id": "vision-model",
            "type": "text",
            "model_spec": {
                "capabilities": {
                    "supportsFunctionCalling": False,
                    "supportsVision": True,
                }
            },
        },
    )

    venice.fetch_models()

    # Flags the catalog omits stay out, so Hermes treats them as unknown.
    assert venice.model_capabilities == {
        "effort-model": {
            "supports_tools": True,
            "supports_reasoning": True,
            "context_window": 262_144,
        },
        "vision-model": {"supports_tools": False, "supports_vision": True},
    }


def test_fallback_models_are_live_in_the_catalog_snapshot(plugin) -> None:
    # GET /models?type=text as of 2026-12-02, one model per line, keeping only
    # the fields this test reads. It does not follow the live catalog: refresh
    # it whenever fallback_models changes, with:
    #
    #   curl -s 'https://api.venice.ai/api/v1/models?type=text' | jq -c '
    #     .data[] | {id, type, model_spec: {
    #       offline: .model_spec.offline,
    #       capabilities: {supportsFunctionCalling:
    #         .model_spec.capabilities.supportsFunctionCalling},
    #       deprecation: .model_spec.deprecation}}
    #     | del(.. | nulls)' > tests/fixtures/models-text.jsonl
    snapshot = [
        json.loads(line)
        for line in (ROOT / "tests/fixtures/models-text.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    venice = plugin.module.venice
    plugin.response = _catalog(*snapshot)

    listed = venice.fetch_models()
    deprecated = {
        model["id"] for model in snapshot if model["model_spec"].get("deprecation")
    }
    expected = [*venice.fallback_models, venice.default_aux_model]

    assert [model for model in expected if model not in listed] == []
    assert [model for model in expected if model in deprecated] == []


def _install_cost_result(monkeypatch: pytest.MonkeyPatch) -> type:
    @dataclass(frozen=True)
    class CostResult:
        amount_usd: Decimal | None
        status: str
        source: str
        label: str
        fetched_at: datetime | None = None
        pricing_version: str | None = None
        notes: tuple[str, ...] = ()

    usage_pricing = types.ModuleType("agent.usage_pricing")
    usage_pricing.CostResult = CostResult
    sys.modules["agent"].usage_pricing = usage_pricing
    monkeypatch.setitem(sys.modules, "agent.usage_pricing", usage_pricing)
    return CostResult


def test_usage_cost_is_estimated_from_live_rates(
    plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = plugin.module
    cost_result = _install_cost_result(monkeypatch)
    _seed(module, _EFFORT_MODEL)
    usage = types.SimpleNamespace(
        input_tokens=1_000_000,
        output_tokens=500_000,
        cache_read_tokens=2_000_000,
        cache_write_tokens=0,
    )

    cost = module.venice.get_usage_cost("effort-model", usage)

    assert isinstance(cost, cost_result)
    # $0.70 + 0.5 × $2.80 + 2 × $0.35
    assert cost.amount_usd == Decimal("2.8")
    assert cost.status == "estimated"
    assert cost.source == "provider_models_api"
    assert cost.label == "~$2.80"
    assert cost.pricing_version == "venice-models-api"


_LONG_CONTEXT_MODEL = {
    "id": "long-context-model",
    "type": "text",
    "model_spec": {
        "capabilities": {"supportsFunctionCalling": True},
        "pricing": {
            "input": {"usd": 0.5, "diem": 0.5},
            "output": {"usd": 2, "diem": 2},
            "cache_input": {"usd": 0.05, "diem": 0.05},
            "cache_write": {"usd": 0.625, "diem": 0.625},
            # No extended cache_write: above the threshold a request with
            # cache writes has no rate for them.
            "extended": {
                "context_token_threshold": 256_000,
                "input": {"usd": 1.5, "diem": 1.5},
                "output": {"usd": 6, "diem": 6},
                "cache_input": {"usd": 0.15, "diem": 0.15},
            },
        },
    },
}


def test_extended_pricing_is_kept_from_the_catalog(plugin) -> None:
    module = plugin.module
    _seed(module, _LONG_CONTEXT_MODEL)

    assert module._catalogs[module.venice.base_url].models["long-context-model"][
        "pricing"
    ] == {
        "prompt": "0.0000005",
        "completion": "0.000002",
        "cache_read": "0.00000005",
        "cache_write": "0.000000625",
        "extended": {
            "context_token_threshold": 256_000,
            "prompt": "0.0000015",
            "completion": "0.000006",
            "cache_read": "0.00000015",
        },
    }


@pytest.mark.parametrize(
    "extended",
    [
        {"input": {"usd": 1.5}, "output": {"usd": 6}},
        {"context_token_threshold": 0, "input": {"usd": 1.5}, "output": {"usd": 6}},
        {"context_token_threshold": "256000", "input": {"usd": 1.5}},
        {"context_token_threshold": True, "input": {"usd": 1.5}},
        [256_000],
    ],
)
def test_extended_pricing_without_a_usable_threshold_is_ignored(
    plugin, extended: Any
) -> None:
    module = plugin.module
    _seed(
        module,
        {
            "id": "odd-model",
            "type": "text",
            "model_spec": {
                "pricing": {
                    "input": {"usd": 0.5},
                    "output": {"usd": 2},
                    "extended": extended,
                }
            },
        },
    )

    assert module._catalogs[module.venice.base_url].models["odd-model"]["pricing"] == {
        "prompt": "0.0000005",
        "completion": "0.000002",
    }


def test_cache_write_rate_comes_only_from_cache_write(plugin) -> None:
    module = plugin.module
    _seed(
        module,
        {
            "id": "cache-model",
            "type": "text",
            "model_spec": {
                "pricing": {
                    "input": {"usd": 1},
                    "output": {"usd": 2},
                    "cache_write": {"usd": 1.25},
                    "cache_output": {"usd": 9},
                }
            },
        },
    )

    assert module._catalogs[module.venice.base_url].models["cache-model"][
        "pricing"
    ] == {"prompt": "0.000001", "completion": "0.000002", "cache_write": "0.00000125"}


@pytest.mark.parametrize(
    ("input_tokens", "cache_read_tokens", "cache_write_tokens", "amount"),
    [
        # Below the threshold; output tokens do not count toward it:
        # 0.2 × $0.50 + 0.1 × $2
        (200_000, 0, 0, "0.3"),
        # At the threshold: 0.2 × $0.50 + 0.056 × $0.05 + 0.1 × $2
        (200_000, 56_000, 0, "0.3028"),
        # Above it, counting cache reads: 0.2 × $1.50 + 0.1 × $0.15 + 0.1 × $6
        (200_000, 100_000, 0, "0.915"),
        # Below it, cache writes use the base rate:
        # 0.2 × $0.50 + 0.01 × $0.625 + 0.1 × $2
        (200_000, 0, 10_000, "0.30625"),
        # Above it, cache writes have no extended rate, so the cost is unknown
        (300_000, 0, 10_000, None),
    ],
)
def test_usage_cost_uses_extended_rates_above_the_threshold(
    plugin,
    monkeypatch: pytest.MonkeyPatch,
    input_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    amount: str | None,
) -> None:
    module = plugin.module
    _install_cost_result(monkeypatch)
    _seed(module, _LONG_CONTEXT_MODEL)
    usage = types.SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=100_000,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
    )

    cost = module.venice.get_usage_cost("long-context-model", usage)

    if amount is None:
        assert cost is None
    else:
        assert cost.amount_usd == Decimal(amount)


def test_usage_cost_uses_an_extended_cache_write_rate(
    plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = plugin.module
    _install_cost_result(monkeypatch)
    model = copy.deepcopy(_LONG_CONTEXT_MODEL)
    model["id"] = "long-context-cache-write-model"
    model["model_spec"]["pricing"]["extended"]["cache_write"] = {
        "usd": 1.875,
        "diem": 1.875,
    }
    _seed(module, model)
    usage = types.SimpleNamespace(
        input_tokens=300_000,
        output_tokens=100_000,
        cache_read_tokens=0,
        cache_write_tokens=10_000,
    )

    cost = module.venice.get_usage_cost("long-context-cache-write-model", usage)

    # 0.3 × $1.50 + 0.01 × $1.875 + 0.1 × $6
    assert cost.amount_usd == Decimal("1.06875")


@pytest.mark.parametrize("bad", ["many", object(), [1], "NaN", float("inf")])
def test_usage_cost_is_unknown_for_a_malformed_token_count(
    plugin, monkeypatch: pytest.MonkeyPatch, bad: Any
) -> None:
    module = plugin.module
    _install_cost_result(monkeypatch)
    _seed(module, _LONG_CONTEXT_MODEL)
    usage = types.SimpleNamespace(
        input_tokens=bad,
        output_tokens=100_000,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )

    assert module.venice.get_usage_cost("long-context-model", usage) is None


def test_usage_cost_without_extended_rates_ignores_prompt_size(
    plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = plugin.module
    _install_cost_result(monkeypatch)
    _seed(module, _EFFORT_MODEL)
    usage = types.SimpleNamespace(
        input_tokens=200_000,
        output_tokens=100_000,
        cache_read_tokens=100_000,
        cache_write_tokens=0,
    )

    cost = module.venice.get_usage_cost("effort-model", usage)

    # 0.2 × $0.70 + 0.1 × $0.35 + 0.1 × $2.80
    assert cost.amount_usd == Decimal("0.455")


def test_usage_cost_is_left_to_hermes_when_unknown(
    plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = plugin.module
    _install_cost_result(monkeypatch)
    usage = types.SimpleNamespace(
        input_tokens=10, output_tokens=10, cache_read_tokens=0, cache_write_tokens=5
    )

    assert module.venice.get_usage_cost("effort-model", usage) is None
    _seed(module, _EFFORT_MODEL)
    assert module.venice.get_usage_cost("unknown-model", usage) is None
    # The model has no cache-write rate, so a response with cache writes is
    # unpriced rather than undercounted.
    assert module.venice.get_usage_cost("effort-model", usage) is None
    assert plugin.requests == []


@pytest.mark.parametrize(
    ("amount", "label"),
    [
        ("0", "$0.00"),
        ("0.0046", "~$0.0046"),
        ("0.00001", "~$<0.0001"),
        ("1.234", "~$1.23"),
    ],
)
def test_cost_label_matches_the_hermes_format(plugin, amount: str, label: str) -> None:
    assert plugin.module._cost_label(Decimal(amount)) == label


def test_model_refresh_drops_the_cached_catalog(plugin) -> None:
    venice = plugin.module.venice
    plugin.response = _catalog(_TOOL_MODEL)

    venice.fetch_models()
    venice.invalidate_catalog_cache()
    venice.fetch_models()

    assert len(plugin.requests) == 2


def test_distribution_exposes_both_discovery_entry_points() -> None:
    entry_points = {
        (entry_point.group, entry_point.name): entry_point.value
        for entry_point in importlib.metadata.distribution(
            "hermes-provider-venice"
        ).entry_points
    }

    assert entry_points[("hermes_agent.plugins", "venice")] == (
        "hermes_provider_venice"
    )
    assert entry_points[("hermes_agent.model_providers", "venice")] == (
        "hermes_provider_venice:register"
    )


def test_release_versions_stay_synchronized(plugin) -> None:
    project_version = tomllib.loads(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]["version"]
    manifest_version = next(
        line.partition(":")[2].strip()
        for line in (ROOT / "src/hermes_provider_venice/plugin.yaml")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.startswith("version:")
    )

    assert plugin.module.__version__ == project_version == manifest_version


def test_github_links_use_the_owning_account() -> None:
    sources = [
        ROOT / "README.md",
        ROOT / "pyproject.toml",
        ROOT / "src/hermes_provider_venice/README.md",
        ROOT / "src/hermes_provider_venice_cli/__init__.py",
    ]
    for path in sources:
        text = path.read_text(encoding="utf-8")
        assert "github.com/joshua-mo" not in text, path
    assert "github.com/veniceai/venice-hermes-plugin" in (
        ROOT / "pyproject.toml"
    ).read_text(encoding="utf-8")


def test_compatibility_installer_copies_only_the_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hermes_provider_venice_cli as cli

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    destination = cli.install()

    assert destination == tmp_path / "plugins" / "model-providers" / "venice"
    # The catalog installs this same directory, so it must hold no CLI or
    # updater code.
    assert sorted(path.name for path in destination.iterdir()) == [
        "README.md",
        "__init__.py",
        "_e2ee.py",
        "plugin.yaml",
    ]
