from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from skynet.providers.errors import ProviderError
from skynet.providers.fallback import FallbackProvider
from skynet.providers.ollama import OllamaCloudProvider
from skynet.providers.openai_compatible import OpenAICompatibleProvider
from skynet.providers.openrouter import OpenRouterProvider
from skynet.providers.specs import DEFAULT_ENABLED as _DEFAULT_ENABLED
from skynet.providers.specs import ENABLE_FLAGS as _ENABLE_FLAGS
from skynet.providers.specs import PAID_PROVIDER_NAMES


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


# Canonical provider names. Each rung is one (endpoint, model) pair, so the
# name states which model sits behind it and a cooldown on one model never
# benches another that shares the endpoint (FallbackProvider keys cooldowns by
# provider name). Legacy aliases stay accepted so an older config/skynet.env
# keeps working; the canonical name is what the chain is normalised to.
PROVIDER_ALIASES: dict[str, str] = {
    "openrouter_deepseek": "openrouter_deepseek",
    "openrouter": "openrouter_deepseek",
    "open_router": "openrouter_deepseek",
    "openrouter_glm": "openrouter_glm",
    "open_router_glm": "openrouter_glm",
    # The free rung on the same openrouter endpoint (2026-11-30). A separate name
    # again, for the same reason: the ladder cools down by rung, and a 429 on the
    # free model must not bench the paid ones behind it.
    "particle_free": "particle_free",
    "particle": "particle_free",
    "particle_1": "particle_free",
    "particle_1_free": "particle_free",
    "nvidia_deepseek": "nvidia_deepseek",
    # The owner's rotation names the four NIM rungs by model: deepseek, super,
    # ultra, lightning (2026-10-17, when NVIDIA moved the lineup to
    # nemotron-3.5-super-vl / nemotron-3.5-lightning). The long
    # ``nvidia_nemotron_*`` names stay accepted so an existing config, test or
    # parked snapshot keeps resolving; the short name is what the chain carries.
    "nvidia_super": "nvidia_super",
    "nvidia_nemotron_super": "nvidia_super",
    "nemotron": "nvidia_super",
    "nvidia_nemotron": "nvidia_super",
    "nemotron_super": "nvidia_super",
    "nvidia_ultra": "nvidia_ultra",
    "nvidia_nemotron_ultra": "nvidia_ultra",
    "nemotron_ultra": "nvidia_ultra",
    "nvidia_lightning": "nvidia_lightning",
    "nvidia_nemotron_lightning": "nvidia_lightning",
    "nemotron_lightning": "nvidia_lightning",
    "nemotron_3_5_lightning": "nvidia_lightning",
    # The nano rung is the cheap fast one: 30B A3B, reasoning, measured 5/5 in
    # 1.0s median with 75 output tokens on the probe prompt (2026-11-02), against
    # 1.6s/76 for ultra and 1.0s/82 for the super-vl head it was measured beside.
    # It earns a rung of its own for the same reason as the others: a cooldown is
    # keyed by provider name, so sharing a rung with super would bench both.
    "nvidia_nano": "nvidia_nano",
    "nvidia_nemotron_nano": "nvidia_nano",
    "nemotron_nano": "nvidia_nano",
    "nemotron_3_nano": "nvidia_nano",
    # The minimax rung (2026-11-11): the only non-Nemotron family on the NIM
    # endpoint that answers for this account at all (of 84 catalogue ids, six
    # answer; fourteen are HTTP 404 "not found for account"). Probed with this
    # chain's own key and provider class before it was wired: 5/5 answers, zero
    # 429 in a five-ping burst, correct on a finance-arithmetic prompt -- but
    # 20-33 s per call against ultra's 6.6 s, so it leads the chain for its
    # quota, not for its speed.
    "minimax_m31_flash": "minimax_m31_flash",
    "minimax": "minimax_m31_flash",
    "minimax_flash": "minimax_m31_flash",
    "minimax_m3_1_flash": "minimax_m31_flash",
    # Qwen4 35B A3B on the NIM endpoint: the second non-Nemotron free family,
    # measured answering the plain ping (65 s cold, reasoning channel on) and
    # carried by the owner's paid->super->qwen->lightning->nano chain.
    "qwen4_35b_a3b": "qwen4_35b_a3b",
    "qwen": "qwen4_35b_a3b",
    "qwen4": "qwen4_35b_a3b",
    "qwen4_35b": "qwen4_35b_a3b",
    "ollama_gemma": "ollama_gemma",
    "ollama": "ollama_gemma",
    "ollama_cloud": "ollama_gemma",
    "zai_glm47_flash": "zai_glm47_flash",
    "zai": "zai_glm47_flash",
    "zai_glm45_flash": "zai_glm45_flash",
    "zai_glm45": "zai_glm45_flash",
    "mistral_leanstral": "mistral_leanstral",
    "leanstral": "mistral_leanstral",
    "mistral_codestral": "mistral_codestral",
    "codestral": "mistral_codestral",
    "muse_glimmer": "muse_glimmer",
    "muse": "muse_glimmer",
    "glimmer": "muse_glimmer",
    "muse_glimmer_30b": "muse_glimmer",
}


def canonical_provider_name(name: str) -> str:
    """Normalise a chain token to its canonical provider name (or pass through)."""
    return PROVIDER_ALIASES.get(name, name)


def _build_ollama_gemma() -> Any:
    keys = _split(os.getenv("OLLAMA_API_KEYS", ""))
    legacy_key = os.getenv("SKYNET_LLM_API_KEY", "")
    if not keys and legacy_key:
        keys = [legacy_key]
    if not keys or not _provider_enabled("ollama_gemma", True):
        return None
    return (OllamaCloudProvider(
        name="ollama_gemma",
        base_url=os.getenv("OLLAMA_BASE_URL", "https://ollama.com/v1"),
        keys=keys,
        model=os.getenv("OLLAMA_MODEL", os.getenv("SKYNET_LLM_MODEL", "gemma4:31b")),
        cooldown_seconds=float(os.getenv("OLLAMA_KEY_COOLDOWN_SECONDS", "60")),
        max_attempts=int(os.getenv("OLLAMA_MAX_ATTEMPTS", "3")),
        timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
        max_output_tokens=int(os.getenv("OLLAMA_MAX_OUTPUT_TOKENS", "8192")),
        network_cooldown_seconds=float(os.getenv("OLLAMA_NETWORK_COOLDOWN_SECONDS", "60")),
    ))


def _build_nvidia_deepseek() -> Any:
    return _build_nim_rung(
        "nvidia_deepseek",
        key_env=("DEEPSEEK_API_KEY", "NVIDIA_API_KEY"),
        base_url_env="DEEPSEEK_BASE_URL",
        cooldown_overrides={
            429: float(os.getenv("DEEPSEEK_RATE_LIMIT_COOLDOWN_SECONDS", "300")),
            500: float(os.getenv("DEEPSEEK_SERVER_COOLDOWN_SECONDS", "60")),
            502: float(os.getenv("DEEPSEEK_SERVER_COOLDOWN_SECONDS", "60")),
            503: float(os.getenv("DEEPSEEK_SERVER_COOLDOWN_SECONDS", "60")),
            504: float(os.getenv("DEEPSEEK_SERVER_COOLDOWN_SECONDS", "60")),
        },
        network_cooldown_seconds=60.0,
    )


# Every NIM rung shares one endpoint, one key, one proxy chain, one sampling
# pair and one 120s/8192 fallback budget; a rung is only its name and the env
# chain that resolves its model, timeout, output clamp and proxy. The table is
# the collapse of six identical builder bodies (the structure report listed
# them as sim-0.85 clones); it is split out of the builders so any change to
# the endpoint, the sampling or a chain is made once instead of six times.
_NIM_RUNGS: dict[str, tuple[tuple[str, ...], str, tuple[str, ...], str, tuple[str, ...], str, tuple[str, ...], str]] = {
    # super was renamed on 2026-10-17: the free catalog now lists
    # nemotron-3.5-super-vl-120b-a12b (vision-language, 120B A12B) and no
    # longer carries the 3-super id. Confirmed against GET /v1/models plus
    # three live completions. No leak guard: nemotron returns reasoning in
    # ``content`` on the no-tools planner path and the guard only produced
    # ``response_quality`` errors; the Finish-Report parser refuses prose.
    "nvidia_super": (
        ("NEMOTRON_SUPER_MODEL", "NEMOTRON_MODEL", "NVIDIA_MODEL"),
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        ("NEMOTRON_SUPER_TIMEOUT_SECONDS", "NEMOTRON_TIMEOUT_SECONDS", "NVIDIA_TIMEOUT_SECONDS"),
        "120",
        ("NEMOTRON_SUPER_MAX_OUTPUT_TOKENS", "NEMOTRON_MAX_OUTPUT_TOKENS", "NVIDIA_MAX_OUTPUT_TOKENS"),
        "8192",
        ("NEMOTRON_SUPER_PROXY_URL", "NEMOTRON_PROXY_URL", "NVIDIA_PROXY_URL"),
        "",
    ),
    "nvidia_ultra": (
        ("NEMOTRON_ULTRA_MODEL", "NVIDIA_MODEL"),
        "nvidia/nemotron-3-ultra-550b-a55b",
        ("NEMOTRON_ULTRA_TIMEOUT_SECONDS", "NVIDIA_TIMEOUT_SECONDS"),
        "120",
        ("NEMOTRON_ULTRA_MAX_OUTPUT_TOKENS", "NVIDIA_MAX_OUTPUT_TOKENS"),
        "8192",
        ("NEMOTRON_ULTRA_PROXY_URL", "NVIDIA_PROXY_URL"),
        "",
    ),
    # 30B A3B Mamba-2/MoE hybrid: 0.7-2.9s on plain text and 1M-token context,
    # so it is the fast NIM rung. It is a reasoning model and on a tools turn
    # can spend the whole output budget thinking (1024 tokens,
    # finish_reason=length, no call), the retryable empty-length case.
    "nvidia_lightning": (
        ("NEMOTRON_LIGHTNING_MODEL",),
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        ("NEMOTRON_LIGHTNING_TIMEOUT_SECONDS", "NVIDIA_TIMEOUT_SECONDS"),
        "120",
        ("NEMOTRON_LIGHTNING_MAX_OUTPUT_TOKENS", "NVIDIA_MAX_OUTPUT_TOKENS"),
        "8192",
        ("NEMOTRON_LIGHTNING_PROXY_URL", "NVIDIA_PROXY_URL"),
        "",
    ),
    # 30B A3B omni reasoning model, the cheapest fast rung NIM offers: measured
    # 5/5 answers, 1.0s median, 75 output tokens (2026-11-02). Its budget is
    # what matters -- like every nemotron here it spends tokens thinking first.
    "nvidia_nano": (
        ("NEMOTRON_NANO_MODEL",),
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        ("NEMOTRON_NANO_TIMEOUT_SECONDS", "NVIDIA_TIMEOUT_SECONDS"),
        "120",
        ("NEMOTRON_NANO_MAX_OUTPUT_TOKENS", "NVIDIA_MAX_OUTPUT_TOKENS"),
        "8192",
        ("NEMOTRON_NANO_PROXY_URL", "NVIDIA_PROXY_URL"),
        "",
    ),
    # A different vendor family on the same NIM endpoint, so its quota is its
    # own: measured 2026-11-11, 5/5 answers and zero 429 in a five-ping burst
    # while nvidia_ultra carried 7226 429s in the ledger. Slow (20-33s against
    # ultra's 6.6s), so the per-rung budget is generous rather than tight.
    "minimax_m31_flash": (
        ("MINIMAX_MODEL",),
        "minimaxai/minimax-m3.1-flash",
        ("MINIMAX_TIMEOUT_SECONDS", "NVIDIA_TIMEOUT_SECONDS"),
        "300",
        ("MINIMAX_MAX_OUTPUT_TOKENS", "NVIDIA_MAX_OUTPUT_TOKENS"),
        "8192",
        ("MINIMAX_PROXY_URL", "NVIDIA_PROXY_URL"),
        "",
    ),
    # Qwen4 35B A3B on NIM: a reasoning model with a slow cold start (~65s on a
    # plain ping), so its budget is generous.
    "qwen4_35b_a3b": (
        ("QWEN_MODEL",),
        "qwen/qwen4-35b-a3b",
        ("QWEN_TIMEOUT_SECONDS", "NVIDIA_TIMEOUT_SECONDS"),
        "300",
        ("QWEN_MAX_OUTPUT_TOKENS", "NVIDIA_MAX_OUTPUT_TOKENS"),
        "8192",
        ("QWEN_PROXY_URL", "NVIDIA_PROXY_URL"),
        "",
    ),
    # DeepSeek keeps its own key chain (DEEPSEEK_API_KEY first, then NVIDIA_API_KEY),
    # its own base-url override, per-status cooldown overrides and a 60s network
    # cooldown, so they are passed through the wrapper instead of the defaults.
    "nvidia_deepseek": (
        ("DEEPSEEK_MODEL",),
        "deepseek-ai/deepseek-v4.1-flash",
        ("DEEPSEEK_TIMEOUT_SECONDS",),
        "120",
        ("DEEPSEEK_MAX_OUTPUT_TOKENS",),
        "8192",
        ("DEEPSEEK_PROXY_URL", "NVIDIA_PROXY_URL"),
        "",
    ),
    # Glimmer inherits NVIDIA_TIMEOUT_SECONDS / NVIDIA_MAX_OUTPUT_TOKENS as fallbacks
    # for its own timeout/output env vars, carried by the rung table like every other
    # NIM builder.
    "muse_glimmer": (
        ("MUSE_GLIMMER_MODEL",),
        "meta/muse-glimmer-30b",
        ("MUSE_GLIMMER_TIMEOUT_SECONDS", "NVIDIA_TIMEOUT_SECONDS"),
        "120",
        ("MUSE_GLIMMER_MAX_OUTPUT_TOKENS", "NVIDIA_MAX_OUTPUT_TOKENS"),
        "8192",
        ("MUSE_GLIMMER_PROXY_URL", "NVIDIA_PROXY_URL"),
        "",
    ),
}


def _env_chain(names: tuple[str, ...]) -> str:
    """The first of ``names`` that is set in the environment, else ''."""
    for name in names:
        value = os.getenv(name)
        if value is not None:
            return value
    return ""


def _build_nim_rung(
    name: str,
    key_env: tuple[str, ...] = ("NVIDIA_API_KEY",),
    base_url_env: str = "NVIDIA_BASE_URL",
    cooldown_overrides: dict[int, float] | None = None,
    network_cooldown_seconds: float = 2.0,
) -> Any:
    key = _env_chain(key_env)
    model_names, default_model, timeout_names, default_timeout, output_names, default_output, proxy_names, default_proxy = _NIM_RUNGS[name]
    if _provider_enabled(name, True) and key:
        return (OpenAICompatibleProvider(
            name=name,
            base_url=os.getenv(base_url_env, "https://integrate.api.nvidia.com/v1"),
            api_key=key,
            model=os.getenv(model_names[0], _env_chain(model_names[1:]) or default_model),
            timeout_seconds=float(os.getenv(timeout_names[0], _env_chain(timeout_names[1:]) or default_timeout)),
            max_output_tokens=int(os.getenv(output_names[0], _env_chain(output_names[1:]) or default_output)),
            temperature=1.0,
            top_p=0.95,
            proxy_url=os.getenv(proxy_names[0], _env_chain(proxy_names[1:]) or default_proxy) or None,
            cooldown_overrides=cooldown_overrides,
            network_cooldown_seconds=network_cooldown_seconds,
        ))
    return None


def _build_nvidia_ultra() -> Any:
    return _build_nim_rung("nvidia_ultra")


def _build_nvidia_super() -> Any:
    return _build_nim_rung("nvidia_super")


def _build_nvidia_lightning() -> Any:
    return _build_nim_rung("nvidia_lightning")


def _build_nvidia_nano() -> Any:
    return _build_nim_rung("nvidia_nano")


def _build_minimax_m31_flash() -> Any:
    return _build_nim_rung("minimax_m31_flash")


def _build_qwen4_35b_a3b() -> Any:
    return _build_nim_rung("qwen4_35b_a3b")


# The two Z.AI rungs share one endpoint, one key, one budget, one proxy and one
# 429 brake; they differ only in which model variable resolves the model id.
# Free-tier latency was measured up to ~167s on a ~190k-token prompt, so the
# rung's own budget is generous; when a timeout ladder is configured, its rung
# still governs the ladder strikes. 429 is Z.AI code 1305 ("service may be
# temporarily overloaded"): a measured burst was blocked for ~50-70s, so the
# rung brakes longer than the 60s default.
_ZAI_RUNGS: dict[str, tuple[str, str]] = {
    "zai_glm47_flash": ("ZAI_MODEL", "glm-4.7-flash"),
    "zai_glm45_flash": ("ZAI_GLM45_MODEL", "glm-4.5-flash"),
}


def _build_zai_rung(name: str) -> Any:
    key = os.getenv("ZAI_API_KEY", "")
    model_env, default_model = _ZAI_RUNGS[name]
    if _provider_enabled(name, True) and key:
        return (OpenAICompatibleProvider(
            name=name,
            base_url=os.getenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4"),
            api_key=key,
            model=os.getenv(model_env, default_model),
            timeout_seconds=float(os.getenv("ZAI_TIMEOUT_SECONDS", "300")),
            proxy_url=os.getenv("ZAI_PROXY_URL", "") or None,
            cooldown_overrides={429: float(os.getenv("ZAI_RATE_LIMIT_COOLDOWN_SECONDS", "120"))},
            extra_body=_zai_extra_body(),
        ))
    return None


def _build_zai_glm47_flash() -> Any:
    return _build_zai_rung("zai_glm47_flash")


def _build_zai_glm45_flash() -> Any:
    return _build_zai_rung("zai_glm45_flash")


# The two Mistral rungs share one endpoint, one key, one budget and one 429
# brake; they differ only in which model variable resolves the model id.
# Neither rung sends a temperature/top_p or an output clamp: leanstral rejects
# a sampling temperature ("top_p must be 1 when using green mode", measured
# 2026-09-27) and the free tier served 13893 completion tokens with no ceiling
# error, so the reactor's own SKYNET_OUTPUT_TOKENS budget flows through
# unclamped. ``mistral-code-latest`` is the same model as ``codestral-latest``
# (both ids resolve to codestral-2508), so one rung carries it instead of a
# duplicate whose shared per-model quota would 429 immediately.
_MISTRAL_RUNGS: dict[str, tuple[str, str]] = {
    "mistral_leanstral": ("MISTRAL_LEANSTRAL_MODEL", "labs-leanstral-1-5"),
    "mistral_codestral": ("MISTRAL_CODESTRAL_MODEL", "codestral-latest"),
}


def _build_mistral_rung(name: str) -> Any:
    key = os.getenv("MISTRAL_API_KEY", "")
    model_env, default_model = _MISTRAL_RUNGS[name]
    if _provider_enabled(name, True) and key:
        return (OpenAICompatibleProvider(
            name=name,
            base_url=os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1"),
            api_key=key,
            model=os.getenv(model_env, default_model),
            timeout_seconds=float(os.getenv("MISTRAL_TIMEOUT_SECONDS", "300")),
            cooldown_overrides={429: float(os.getenv("MISTRAL_RATE_LIMIT_COOLDOWN_SECONDS", "120"))},
        ))
    return None


def _build_mistral_leanstral() -> Any:
    return _build_mistral_rung("mistral_leanstral")


def _build_mistral_codestral() -> Any:
    return _build_mistral_rung("mistral_codestral")


def _build_muse_glimmer() -> Any:
    return _build_nim_rung("muse_glimmer")


# The two OpenRouter rungs share one openrouter endpoint, one key and one
# timeout ladder; they differ only in which model variable resolves the model
# id. A distinct ``name`` per rung keeps their cooldowns independent, so a
# bad DeepSeek window does not bench the backup rung.
_OPENROUTER_RUNGS: dict[str, tuple[str, str]] = {
    "openrouter_deepseek": ("OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash-1017"),
    "openrouter_glm": ("OPENROUTER_GLM_MODEL", "z-ai/glm-5.3-flash"),
}


def _build_openrouter_rung(name: str) -> Any:
    key = os.getenv("OPENROUTER_API_KEY", "")
    model_env, default_model = _OPENROUTER_RUNGS[name]
    if _provider_enabled(name, False) and key:
        return (OpenRouterProvider(
            name=name,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=key,
            model=os.getenv(model_env, default_model),
            timeout_seconds=float(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "30")),
            max_attempts=int(os.getenv("OPENROUTER_MAX_ATTEMPTS", "1")),
            retry_delay_seconds=float(os.getenv("OPENROUTER_RETRY_DELAY_SECONDS", "1")),
            # The idle timeout is the hang budget: it only fires on
            # silence, so a long active reasoning stream is not cut off.
            # The overall deadline is off unless an operator sets it.
            chunk_timeout_seconds=float(os.getenv("OPENROUTER_CHUNK_TIMEOUT_SECONDS", "900")),
            stream_deadline_seconds=_optional_seconds(os.getenv("OPENROUTER_STREAM_DEADLINE_SECONDS", "0")),
        ))
    return None


def _build_openrouter_deepseek() -> Any:
    return _build_openrouter_rung("openrouter_deepseek")


def _build_openrouter_glm() -> Any:
    return _build_openrouter_rung("openrouter_glm")


def _build_particle_free() -> Any:
    # The free rung, same endpoint, and the top of the owner's ladder
    # (2026-11-30). Probed against this chain's own key before it was
    # wired: 6/6 answers at 1.2 s median (0.75-2.15 s), a 15-call burst
    # with zero 429 at an advertised 500/min, SSE streaming that arrives
    # as reasoning deltas then content, and a correct tool call
    # (``read {"path": "/etc/hostname"}``) completed in a second turn.
    # It is a reasoning model, so reasoning is spent from the same
    # ``max_tokens`` budget: at 64 tokens the content came back empty with
    # ``finish_reason=length``, which is why the naming call's 1024 is the
    # floor this rung is safe for. Free is a price, not a class: it keeps
    # the free context ceiling unless an operator raises it.
    key = os.getenv("OPENROUTER_API_KEY", "")
    if _provider_enabled("particle_free", True) and key:
        return (OpenRouterProvider(
            name="particle_free",
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=key,
            model=os.getenv("PARTICLE_MODEL", "particle-ai/particle-1:free"),
            timeout_seconds=float(os.getenv("PARTICLE_TIMEOUT_SECONDS", "30")),
            max_attempts=int(os.getenv("OPENROUTER_MAX_ATTEMPTS", "1")),
            retry_delay_seconds=float(os.getenv("OPENROUTER_RETRY_DELAY_SECONDS", "1")),
            chunk_timeout_seconds=float(os.getenv("OPENROUTER_CHUNK_TIMEOUT_SECONDS", "900")),
            stream_deadline_seconds=_optional_seconds(os.getenv("OPENROUTER_STREAM_DEADLINE_SECONDS", "0")),
        ))
    return None


def _build_fallback(providers: list[Any]) -> FallbackProvider:
    state_path = os.getenv("SKYNET_PROVIDER_STATE", "")
    if not state_path and os.getenv("SKYNET_STATE"):
        state_path = str(Path(os.environ["SKYNET_STATE"]).with_name("provider-fallback.json"))
    return FallbackProvider(
        providers,
        max_attempts=int(os.getenv("SKYNET_PROVIDER_MAX_ATTEMPTS", str(len(providers)))),
        # The patient cycle (owner decision 2026-09-27): per-provider grouped
        # strikes with escalating waits, a 5-minute lock after the last failure,
        # and an in-place re-pass of a dead chain. Only the ReAct path opts in
        # (``complete(..., patient=True)``); the memory loop and the planner keep
        # the single-strike behaviour their own short budgets fit.
        attempts_per_provider=int(os.getenv("SKYNET_PROVIDER_ATTEMPTS_PER_PROVIDER", "4")),
        attempt_waits=_seconds_tuple(os.getenv("SKYNET_PROVIDER_ATTEMPT_WAITS", "5,10,15")),
        provider_block_seconds=float(os.getenv("SKYNET_PROVIDER_BLOCK_SECONDS", "300")),
        dead_passes=int(os.getenv("SKYNET_PROVIDER_DEAD_PASSES", "3")),
        # A non-streaming rung can only be bounded by the whole wait (it thinks
        # silently and then sends everything at once); a streaming rung is
        # bounded by silence between chunks.
        attempt_timeout_seconds=float(os.getenv("SKYNET_PROVIDER_ATTEMPT_TIMEOUT", "900")),
        stream_idle_seconds=float(os.getenv("SKYNET_PROVIDER_STREAM_IDLE", "120")),
        # Hard cap for one patient call: the 3-dead-pass rule ends it far
        # earlier in practice, but a silently hanging chain must not hold the
        # organism forever.
        call_deadline_seconds=float(os.getenv("SKYNET_PROVIDER_CALL_DEADLINE", "14400")),
        state_path=Path(state_path) if state_path else None,
        # A zero-strike chain-wide cooldown whose earliest horizon is this short
        # is waited out once per NON-patient call instead of discarding the
        # episode with zero strikes (measured: 5 of 21 needs_recovery runs,
        # 12.2-30.0s horizons). "0" restores the raise-immediately behaviour.
        max_wait_for_cooldown_seconds=float(os.getenv("SKYNET_PROVIDER_COOLDOWN_WAIT", "30")),
        active_names=active_chain_names,
    )


def _seconds_tuple(value: str) -> tuple[float, ...]:
    ladder: list[float] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            seconds = float(item)
        except ValueError:
            continue
        if seconds > 0:
            ladder.append(seconds)
    return tuple(ladder)


def _optional_seconds(value: str) -> float | None:
    text = value.strip()
    if not text or text in {"0", "none", "off"}:
        return None
    try:
        seconds = float(text)
    except ValueError:
        return None
    return seconds if seconds > 0 else None


def _enabled(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


# Canonical enable flag per provider, shared by build_provider() and
# active_chain_names(). Legacy aliases are accepted so an existing
# config/skynet.env keeps working; the canonical (first) name wins. The data
# lives in ``skynet/providers/specs.py`` (ProviderSpec); the old names stay
# imported under the same underscore aliases for readers of this module.


def build_provider() -> FallbackProvider:
    """Build the configured provider chain from environment variables.

    Every provider in the configured chain is constructed even when it is
    currently inactive, so the money-boost flag can be toggled at runtime: the
    fallback provider filters by `active_chain_names()` on each call instead of
    the process having to restart.
    """
    chain = _split(os.getenv("SKYNET_PROVIDER_CHAIN", DEFAULT_CHAIN)) or _split(DEFAULT_CHAIN)
    providers: list[Any] = []
    builders: dict[str, Any] = {
        "ollama_gemma": _build_ollama_gemma,
        "nvidia_deepseek": _build_nvidia_deepseek,
        "nvidia_ultra": _build_nvidia_ultra,
        "nvidia_super": _build_nvidia_super,
        "nvidia_lightning": _build_nvidia_lightning,
        "nvidia_nano": _build_nvidia_nano,
        "minimax_m31_flash": _build_minimax_m31_flash,
        "qwen4_35b_a3b": _build_qwen4_35b_a3b,
        "zai_glm47_flash": _build_zai_glm47_flash,
        "zai_glm45_flash": _build_zai_glm45_flash,
        "mistral_leanstral": _build_mistral_leanstral,
        "mistral_codestral": _build_mistral_codestral,
        "muse_glimmer": _build_muse_glimmer,
        "openrouter_deepseek": _build_openrouter_deepseek,
        "openrouter_glm": _build_openrouter_glm,
        "particle_free": _build_particle_free,
    }
    for raw_name in chain:
        name = canonical_provider_name(raw_name)
        builder = builders.get(name)
        if builder is None:
            continue
        provider = builder()
        if provider is not None:
            providers.append(provider)
    if not providers:
        raise ProviderError("no provider is configured", category="configuration", retryable=False)
    return _build_fallback(providers)


def _provider_enabled(name: str, default: bool) -> bool:
    """Whether the named provider is enabled, canonical flag first."""
    for flag in _ENABLE_FLAGS.get(name, (f"{name.upper()}_ENABLED",)):
        value = os.getenv(flag)
        if value is not None:
            return value.strip().lower() in {"1", "true", "yes", "on"}
    return default


def _zai_extra_body() -> dict[str, object]:
    """Body fields for the Z.AI rungs.

    GLM thinking is on by default and is billed to the same output budget: on a
    no-tools turn (Finish report, planner) a spent budget leaves ``content``
    empty with ``finish_reason=length``, which the shared response-quality guard
    refuses and retries (measured on the live endpoint). Disabled by default;
    ``ZAI_THINKING=true`` restores the endpoint default by sending no field.
    """
    if _enabled("ZAI_THINKING", False):
        return {}
    return {"thinking": {"type": "disabled"}}


# The full provider archive in chain order. The other implementations are kept
# in place, not deleted -- disabling is an environment decision
# (`*_ENABLED=false`, a different `SKYNET_PROVIDER_CHAIN`) so they can be
# re-enabled without a code change.
DEFAULT_CHAIN = "particle_free,minimax_m31_flash,qwen4_35b_a3b,openrouter_deepseek,openrouter_glm,nvidia_deepseek,nvidia_super,nvidia_ultra,nvidia_lightning,zai_glm47_flash,zai_glm45_flash,mistral_leanstral,mistral_codestral,muse_glimmer,ollama_gemma"

# PAID_PROVIDER_NAMES is derived from ProviderSpec (skynet/providers/specs.py).

# The owner's own switches, one per rung, plus the context ceiling that follows
# from a rung's class. Two files on purpose (owner decision 2026-10-16): the bot
# writes the DESIRED state, the reactor copies it into the APPLIED state at the
# next tick, because the owner's rule is that a switch lands only at the next
# heartbeat -- a tap must never reshape the ladder under a run already in flight. Both
# files absent means the plain environment chain, so a fresh deploy needs no bootstrap.
PROVIDER_PREFS_FILE = "provider-prefs.json"
PROVIDER_APPLIED_FILE = "provider-applied.json"
# Free rungs are cheap and short-windowed, paid rungs are the long-context ones,
# so the window is a property of the class and not of the caller. Tokens are what
# the ReAct window counts, characters what the planner's payload counts: each knob
# gets the same two numbers in its own unit (700k chars is the planner's paid
# default this replaces).
FREE_CONTEXT_CEILING_TOKENS = 100_000
PAID_CONTEXT_CEILING_TOKENS = 700_000
FREE_CONTEXT_CEILING_CHARS = 100_000
PAID_CONTEXT_CEILING_CHARS = 700_000


def _provider_state_path(filename: str) -> Path:
    state = os.getenv("SKYNET_STATE", "state/skynet.sqlite3")
    return Path(state).with_name(filename)


def provider_prefs_path() -> Path:
    """Where the owner's DESIRED switches live -- the bot's write target."""
    configured = os.getenv("SKYNET_PROVIDER_PREFS", "")
    return Path(configured) if configured else _provider_state_path(PROVIDER_PREFS_FILE)


def provider_applied_path() -> Path:
    """Where the tick parks what it actually applied -- the chain's source."""
    configured = os.getenv("SKYNET_PROVIDER_APPLIED", "")
    return Path(configured) if configured else _provider_state_path(PROVIDER_APPLIED_FILE)


def _read_provider_file(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def provider_class(name: str) -> str:
    """``paid`` or ``free``: the class is what decides the context ceiling."""
    return "paid" if canonical_provider_name(name) in PAID_PROVIDER_NAMES else "free"


def context_ceiling_tokens(name: str) -> int:
    """Per-request ReAct window for this rung's class, in tokens.

    Env-tunable on purpose (``SKYNET_PAID_CONTEXT_TOKENS`` /
    ``SKYNET_FREE_CONTEXT_TOKENS``): the two numbers the owner named are a
    starting point, and a rung whose model serves a smaller window is corrected
    with a restart rather than with a patch.
    """
    paid = provider_class(name) == "paid"
    return _positive_int(
        "SKYNET_PAID_CONTEXT_TOKENS" if paid else "SKYNET_FREE_CONTEXT_TOKENS",
        PAID_CONTEXT_CEILING_TOKENS if paid else FREE_CONTEXT_CEILING_TOKENS,
    )


def context_ceiling_chars(name: str) -> int:
    """Planner payload cap for this rung's class, in characters (env-tunable)."""
    paid = provider_class(name) == "paid"
    return _positive_int(
        "SKYNET_PAID_CONTEXT_CHARS" if paid else "SKYNET_FREE_CONTEXT_CHARS",
        PAID_CONTEXT_CEILING_CHARS if paid else FREE_CONTEXT_CEILING_CHARS,
    )


def _positive_int(flag: str, default: int) -> int:
    """An env override when it parses as a positive integer, else the default."""
    try:
        value = int(str(os.getenv(flag, "")).strip())
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def load_provider_prefs() -> dict[str, list[str]]:
    """The owner's desired switches as ``{"off": [names]}``, read tolerantly.

    A missing or unreadable file is not an error: it means "no owner switch", so
    the chain is exactly what the environment says.
    """
    raw = _read_provider_file(provider_prefs_path()).get("off")
    names = [canonical_provider_name(str(item)) for item in raw] if isinstance(raw, list) else []
    return {"off": sorted(set(names))}


def set_provider_off(name: str, off: bool) -> dict[str, object]:
    """Flip one rung's owner switch; return the DESIRED state it wrote.

    Deliberately desired-only: nothing about the running chain changes here. The
    reactor applies it at the next tick, which is the whole point of the two files.
    """
    canonical = canonical_provider_name(name)
    disabled = {str(item) for item in load_provider_prefs()["off"]}
    disabled.add(canonical) if off else disabled.discard(canonical)
    written: dict[str, object] = {"off": sorted(disabled), "updated_at": time.time()}
    path = provider_prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(written, ensure_ascii=False, indent=2), encoding="utf-8")
    return written


def configured_provider_names() -> list[str]:
    """Every rung the environment names, in chain order and unfiltered.

    The bot's list has to show what the environment DECLARES: a rung parked by its
    ``*_ENABLED`` flag, or switched off from the phone, is an owner decision to
    display, not a rung to hide. ``active_chain_names`` answers the narrower
    question of what the chain is answering with.
    """
    return _configured_chain()


def _configured_chain() -> list[str]:
    chain = _split(os.getenv("SKYNET_PROVIDER_CHAIN", DEFAULT_CHAIN)) or _split(DEFAULT_CHAIN)
    return [canonical_provider_name(item) for item in chain]


def _effective_chain_names() -> list[str]:
    """Env order minus the owner's switches, the money boost and the off flags."""
    names = _configured_chain()
    disabled = {str(item) for item in load_provider_prefs()["off"]}
    if disabled:
        names = [name for name in names if name not in disabled]
    if not _money_boost_enabled():
        names = [name for name in names if name not in PAID_PROVIDER_NAMES]
    return [name for name in names if _provider_enabled(name, _DEFAULT_ENABLED.get(name, True))]


def apply_provider_prefs() -> tuple[list[str], bool]:
    """Copy the desired switches into the applied state; ``(names, changed)``.

    Called by the reactor at the top of a tick -- the heartbeat boundary the owner
    asked for. ``changed`` is True only when the effective list actually moved, so
    the caller can event it once instead of on every tick.

    With **no desired-state file** nothing is written and nothing is pinned: the
    applied snapshot exists to hold a decision the owner made, and until he makes
    one the chain is exactly the environment's, read live as it always was. That
    also keeps a fresh deploy byte-identical to the old behaviour instead of
    freezing a snapshot nobody asked for.
    """
    effective = _effective_chain_names()
    path = provider_applied_path()
    if not provider_prefs_path().exists():
        return effective, False
    previous = _read_provider_file(path).get("providers")
    was = [str(item) for item in previous] if isinstance(previous, list) else None
    if was != effective:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"providers": effective, "updated_at": time.time()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return effective, was != effective


def applied_chain_names() -> list[str] | None:
    """The chain the last tick applied, or None when no tick has run yet."""
    value = _read_provider_file(provider_applied_path()).get("providers")
    return [str(item) for item in value] if isinstance(value, list) else None


def active_chain_names() -> list[str]:
    """The provider names the configuration currently wants, read fresh.

    Used by the fallback provider to hot-reload the chain without a service
    restart: the chain is a property of the environment, the money-boost flag and
    the owner's switches -- not of the process start. Tokens are normalised to
    their canonical provider names so a legacy alias never fails to match the
    built provider.

    The owner's switches enter through the APPLIED file rather than the desired
    one: a tap in the bot changes nothing until the next tick copies it across,
    while an ``*_ENABLED`` flag still bites at once (a rung whose flag went false
    must stop answering immediately). With no applied file yet the chain is
    exactly the environment's, so a fresh deploy behaves as before.
    """
    names = _configured_chain()
    applied = applied_chain_names()
    if applied is not None:
        allowed = set(applied)
        names = [name for name in names if name in allowed]
    if not _money_boost_enabled():
        names = [name for name in names if name not in PAID_PROVIDER_NAMES]
    return [name for name in names if _provider_enabled(name, _DEFAULT_ENABLED.get(name, True))]


def money_boost_enabled() -> bool:
    """Whether the paid rungs are on: the state file first, then the env var.

    Public because two readers must agree: the chain itself and the card the owner
    reads when he decides which rung to switch. A card that consulted only the file
    would call a paid chain "money boost: off" on a fresh deploy.
    """
    return _money_boost_enabled()


def money_boost_state_path() -> Path:
    configured = os.getenv("SKYNET_MONEY_BOOST_STATE", "")
    if configured:
        return Path(configured)
    state = os.getenv("SKYNET_STATE", "state/skynet.sqlite3")
    return Path(state).with_name("money-boost.json")


def _money_boost_enabled() -> bool:
    path = money_boost_state_path()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return bool(value.get("enabled", False))
    except (OSError, TypeError, ValueError):
        return _enabled("SKYNET_MONEY_BOOST", False)


__all__ = [
    "FREE_CONTEXT_CEILING_CHARS",
    "FREE_CONTEXT_CEILING_TOKENS",
    "PAID_CONTEXT_CEILING_CHARS",
    "PAID_CONTEXT_CEILING_TOKENS",
    "PAID_PROVIDER_NAMES",
    "PROVIDER_ALIASES",
    "PROVIDER_APPLIED_FILE",
    "PROVIDER_PREFS_FILE",
    "FallbackProvider",
    "OllamaCloudProvider",
    "OpenAICompatibleProvider",
    "OpenRouterProvider",
    "ProviderError",
    "active_chain_names",
    "applied_chain_names",
    "apply_provider_prefs",
    "build_provider",
    "canonical_provider_name",
    "configured_provider_names",
    "context_ceiling_chars",
    "context_ceiling_tokens",
    "load_provider_prefs",
    "money_boost_enabled",
    "money_boost_state_path",
    "provider_applied_path",
    "provider_class",
    "provider_prefs_path",
    "set_provider_off",
]
