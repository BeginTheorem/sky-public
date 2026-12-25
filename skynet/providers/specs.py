"""Declarative provider spec table: one entry per rung's enablement metadata.

The enable flags, the default-enabled map and the paid set were three parallel
dictionaries in ``providers/__init__.py`` kept in step by hand (adding a rung
meant editing five places). ``ProviderSpec`` ties one rung's flags and class
together; the dictionaries the factory reads are derived from it. Behaviour is
unchanged: the same flags, the same defaults, the same paid set.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    """One rung's registry entry: its name, env gates and money class."""

    name: str
    enable_flags: tuple[str, ...]
    default_enabled: bool = True
    paid: bool = False


# Canonical rungs. The comments that used to sit in the three dicts live here.
_PROVIDER_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec("ollama_gemma", ("OLLAMA_GEMMA_ENABLED", "OLLAMA_ENABLED")),
    ProviderSpec("nvidia_deepseek", ("NVIDIA_DEEPSEEK_ENABLED", "DEEPSEEK_ENABLED")),
    ProviderSpec("nvidia_ultra", ("NEMOTRON_ULTRA_ENABLED", "NVIDIA_ENABLED")),
    ProviderSpec("nvidia_super", ("NEMOTRON_SUPER_ENABLED", "NEMOTRON_ENABLED", "NVIDIA_ENABLED")),
    ProviderSpec("nvidia_lightning", ("NEMOTRON_LIGHTNING_ENABLED", "NVIDIA_ENABLED")),
    ProviderSpec("nvidia_nano", ("NEMOTRON_NANO_ENABLED", "NVIDIA_ENABLED")),
    ProviderSpec("minimax_m31_flash", ("MINIMAX_ENABLED", "NVIDIA_ENABLED")),
    ProviderSpec("qwen4_35b_a3b", ("QWEN_ENABLED", "NVIDIA_ENABLED")),
    # Paid openrouter rungs: off unless OPENROUTER_ENABLED turns them on.
    ProviderSpec("openrouter_deepseek", ("OPENROUTER_ENABLED",), default_enabled=False, paid=True),
    # The backup rung gets its own canonical flag ahead of the shared one, so a
    # model the key does not carry can be parked without benching the primary on
    # the same endpoint (a missing model answers 403 -> auth -> chain-fatal).
    ProviderSpec("openrouter_glm", ("OPENROUTER_GLM_ENABLED", "OPENROUTER_ENABLED"), default_enabled=False, paid=True),
    # Free rung with its own switch ahead of the shared key gate; not paid, so
    # money-boost is off the question for it.
    ProviderSpec("particle_free", ("PARTICLE_ENABLED", "OPENROUTER_ENABLED")),
    ProviderSpec("zai_glm47_flash", ("ZAI_ENABLED",)),
    ProviderSpec("zai_glm45_flash", ("ZAI_ENABLED",)),
    ProviderSpec("mistral_leanstral", ("MISTRAL_ENABLED",)),
    ProviderSpec("mistral_codestral", ("MISTRAL_ENABLED",)),
    ProviderSpec("muse_glimmer", ("MUSE_GLIMMER_ENABLED", "NVIDIA_ENABLED")),
)

PROVIDER_SPECS: dict[str, ProviderSpec] = {spec.name: spec for spec in _PROVIDER_SPECS}

ENABLE_FLAGS: dict[str, tuple[str, ...]] = {spec.name: spec.enable_flags for spec in _PROVIDER_SPECS}

# Providers that are off unless an explicit flag turns them on.
DEFAULT_ENABLED: dict[str, bool] = {spec.name: spec.default_enabled for spec in _PROVIDER_SPECS if not spec.default_enabled}

# Providers that are only active while money-boost is on.
PAID_PROVIDER_NAMES: frozenset[str] = frozenset(spec.name for spec in _PROVIDER_SPECS if spec.paid)


def provider_spec(name: str) -> ProviderSpec | None:
    """The spec for a canonical rung name, or ``None`` for an unregistered one."""
    return PROVIDER_SPECS.get(name)
