"""The particle rung: a free 1M-context model at the top of the ladder.

Probed against this chain's own key on 2026-11-30, before any wiring:

    ping x6            6/6 HTTP 200, 1.18 s median (0.75-2.15 s), no 429
    burst x15          all 200, wall 14.6 s, advertised X-RateLimit-Limit 500/min
    stream             SSE: content-type text/event-stream, reasoning deltas then
                       content, 12 chunks, correct text on the last four
    tool round-trip    complete(message, tool)->complete(tool result) finished in
                       1.4 s + 0.6 s with finish_reason=stop and no stray call
    long prompt        9 090 prompt tokens accepted in 1.1 s

and one property that shaped the wiring: reasoning is spent from the same
``max_tokens`` budget, so a 64-token call returns ``finish_reason=length`` with empty
content. The naming call's 1024 tokens is the smallest budget in the reactor, so it is
the floor this rung is safe behind.

These tests pin what the wiring promises: the rung leads the chain in the configured
order, it is built from the openrouter key under its own switch, it is NOT a paid rung (a
free model must not disappear when money-boost is off), and its free-class context
ceiling applies until an operator raises it.
"""

from __future__ import annotations

import os
import unittest
from typing import Any, cast
from unittest.mock import patch

from skynet.providers import (
    FREE_CONTEXT_CEILING_TOKENS,
    OpenRouterProvider,
    active_chain_names,
    build_provider,
    canonical_provider_name,
    context_ceiling_tokens,
    provider_class,
)

PARTICLE_MODEL = "particle-ai/particle-1:free"


def _environment(**overrides: str) -> dict[str, str]:
    # The neighbour is a free rung on purpose: with money-boost off the paid rungs
    # leave the chain, and these tests are not about that filter.
    base = {
        "SKYNET_PROVIDER_CHAIN": "particle_free,nvidia_super",
        "OPENROUTER_API_KEY": "openrouter-secret",
        "OPENROUTER_ENABLED": "true",
        "NVIDIA_API_KEY": "nvidia-secret",
        "NEMOTRON_SUPER_ENABLED": "true",
    }
    base.update(overrides)
    return base


class ParticleRungTests(unittest.TestCase):
    def test_the_rung_leads_the_chain_and_carries_the_free_model(self) -> None:
        with patch.dict(os.environ, _environment(), clear=True):
            provider = cast(Any, build_provider())
            self.assertEqual(active_chain_names(), ["particle_free", "nvidia_super"])
        self.assertEqual([item.name for item in provider.providers], ["particle_free", "nvidia_super"])
        particle = cast(OpenRouterProvider, provider.providers[0])
        self.assertEqual(particle.model, PARTICLE_MODEL)
        self.assertEqual(particle.base_url, "https://openrouter.ai/api/v1")

    def test_its_own_flag_parks_it_without_benching_its_neighbours(self) -> None:
        with patch.dict(os.environ, _environment(PARTICLE_ENABLED="false"), clear=True):
            provider = cast(Any, build_provider())
            self.assertEqual(active_chain_names(), ["nvidia_super"])
        self.assertEqual([item.name for item in provider.providers], ["nvidia_super"])
        # The shared switch still governs it, the way it governs the paid rungs:
        # the key gate parks this rung alone and leaves the neighbours standing.
        with patch.dict(os.environ, _environment(OPENROUTER_ENABLED="false"), clear=True):
            self.assertEqual(active_chain_names(), ["nvidia_super"])

    def test_the_legacy_tokens_resolve_to_the_canonical_name(self) -> None:
        for token in ("particle", "particle_1", "particle_1_free", "particle_free"):
            self.assertEqual(canonical_provider_name(token), "particle_free")
        with patch.dict(os.environ, _environment(SKYNET_PROVIDER_CHAIN="particle"), clear=True):
            self.assertEqual(active_chain_names(), ["particle_free"])

    def test_model_and_timeout_are_overridable_from_the_environment(self) -> None:
        with patch.dict(
            os.environ,
            _environment(PARTICLE_MODEL="particle-ai/particle-1", PARTICLE_TIMEOUT_SECONDS="90"),
            clear=True,
        ):
            provider = cast(Any, build_provider())
        particle = cast(OpenRouterProvider, provider.providers[0])
        self.assertEqual(particle.model, "particle-ai/particle-1")
        self.assertEqual(particle.timeout_seconds, 90.0)

    def test_a_free_rung_survives_money_boost_being_off(self) -> None:
        """Free is a price, not a class: the paid rungs drop, this one stays."""
        self.assertEqual(provider_class("particle_free"), "free")
        paid_chain = _environment(
            SKYNET_PROVIDER_CHAIN="particle_free,openrouter_glm", OPENROUTER_GLM_ENABLED="true"
        )
        with patch.dict(os.environ, paid_chain, clear=True):
            self.assertEqual(active_chain_names(), ["particle_free"])
        with patch.dict(os.environ, dict(paid_chain, SKYNET_MONEY_BOOST="true"), clear=True):
            self.assertEqual(active_chain_names(), ["particle_free", "openrouter_glm"])

    def test_the_context_ceiling_follows_the_free_class(self) -> None:
        with patch.dict(os.environ, _environment(), clear=True):
            self.assertEqual(context_ceiling_tokens("particle_free"), FREE_CONTEXT_CEILING_TOKENS)
        # A 1M window does not change the class; an operator raises the ceiling.
        with patch.dict(os.environ, _environment(SKYNET_FREE_CONTEXT_TOKENS="400000"), clear=True):
            self.assertEqual(context_ceiling_tokens("particle_free"), 400_000)


if __name__ == "__main__":
    unittest.main()
