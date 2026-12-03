"""The minimax rung and the owner's strike ladder (2026-11-11).

Owner's order: put minimax first, then super-vl, then ultra, and make the ladder
strike **three times** at the head rung, wait a little, move to the second, and so
on -- and only after the whole ladder is exhausted stop and wait long.

Why a rung of its own rather than a shared NIM rung: `FallbackProvider` keys
cooldowns by provider name, and this is a different vendor family behind the same
endpoint, so its quota is its own. Measured 2026-11-11 with this chain's key and
provider class (interleaved, 5 pings each):

    minimaxai/minimax-m3.1-flash     5/5 answers, 0x429, 20-33 s
    nvidia/nemotron-3.5-super-vl...  5/5 answers, 0x429,  1.4 s median
    nvidia/nemotron-3-ultra-550b...  4/5 answers, 1x429,  1.4 s median

against 7226 recorded 429s on `nvidia_ultra` in the ledger -- the head of the
ladder was moved for its quota, not for its speed.

These tests pin what the wiring promises: the rung is built in the configured
order, it can be parked by its own flag without benching its neighbours, the
legacy tokens resolve to the canonical name, model and budget are overridable,
and the ladder shape the owner asked for (three grouped strikes per rung, then
the next rung, then the rungs stay locked) is what the fallback provider does.
"""

from __future__ import annotations

import os
import unittest
from typing import Any, cast
from unittest.mock import patch

from skynet.models import ModelTurn
from skynet.providers import OpenAICompatibleProvider, active_chain_names, build_provider
from skynet.providers.errors import ProviderError
from skynet.providers.fallback import FallbackProvider

MINIMAX_MODEL = "minimaxai/minimax-m3.1-flash"
OWNER_CHAIN = "minimax_m31_flash,nvidia_super,nvidia_ultra"


def _environment(**overrides: str) -> dict[str, str]:
    base = {
        "SKYNET_PROVIDER_CHAIN": OWNER_CHAIN,
        "NVIDIA_API_KEY": "nvidia-secret",
    }
    base.update(overrides)
    return base


class MinimaxRungTests(unittest.TestCase):
    def test_the_rung_leads_the_chain_in_the_configured_order(self) -> None:
        with patch.dict(os.environ, _environment(), clear=True):
            provider = cast(Any, build_provider())
            self.assertEqual(active_chain_names(), ["minimax_m31_flash", "nvidia_super", "nvidia_ultra"])
        self.assertEqual(
            [item.name for item in provider.providers],
            ["minimax_m31_flash", "nvidia_super", "nvidia_ultra"],
        )
        head = cast(OpenAICompatibleProvider, provider.providers[0])
        self.assertEqual(head.model, MINIMAX_MODEL)
        self.assertEqual(head.max_output_tokens, 8192)

    def test_the_rung_is_parked_by_its_own_flag_without_benching_its_neighbours(self) -> None:
        with patch.dict(os.environ, _environment(MINIMAX_ENABLED="false"), clear=True):
            provider = cast(Any, build_provider())
            self.assertEqual(active_chain_names(), ["nvidia_super", "nvidia_ultra"])
        self.assertEqual([item.name for item in provider.providers], ["nvidia_super", "nvidia_ultra"])
        # The shared NVIDIA switch still governs it, the same way it governs the nemotrons.
        with patch.dict(os.environ, _environment(NVIDIA_ENABLED="false"), clear=True):
            self.assertEqual(active_chain_names(), [])

    def test_legacy_tokens_resolve_to_the_canonical_name(self) -> None:
        for token in ("minimax", "minimax_flash", "minimax_m3_1_flash"):
            with patch.dict(os.environ, _environment(SKYNET_PROVIDER_CHAIN=token), clear=True):
                provider = cast(Any, build_provider())
                self.assertEqual(active_chain_names(), ["minimax_m31_flash"])
            self.assertEqual([item.name for item in provider.providers], ["minimax_m31_flash"])

    def test_model_and_budget_are_overridable_from_the_environment(self) -> None:
        with patch.dict(
            os.environ,
            _environment(MINIMAX_MODEL="minimaxai/some-other-flash", MINIMAX_MAX_OUTPUT_TOKENS="4096"),
            clear=True,
        ):
            provider = cast(Any, build_provider())
        head = cast(OpenAICompatibleProvider, provider.providers[0])
        self.assertEqual(head.model, "minimaxai/some-other-flash")
        self.assertEqual(head.max_output_tokens, 4096)


class StrikeLadderTests(unittest.TestCase):
    """The owner's scheme, as numbers and as observed order of strikes."""

    class _Down:
        def __init__(self, name: str) -> None:
            self.name = name

        def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
            raise ProviderError("busy", category="server", retryable=True)

    def test_the_configured_scheme_is_three_grouped_strikes_and_one_pass(self) -> None:
        with patch.dict(
            os.environ,
            _environment(
                SKYNET_PROVIDER_ATTEMPTS_PER_PROVIDER="3",
                SKYNET_PROVIDER_ATTEMPT_WAITS="5,10",
                SKYNET_PROVIDER_BLOCK_SECONDS="300",
                SKYNET_PROVIDER_DEAD_PASSES="1",
            ),
            clear=True,
        ):
            provider = cast(Any, build_provider())
        self.assertEqual(provider.attempts_per_provider, 3)
        self.assertEqual(provider.attempt_waits, (5.0, 10.0))
        self.assertEqual(provider.provider_block_seconds, 300.0)
        # One pass through the ladder, then the chain raises and the reactor owns
        # the long wait (SKYNET_PROVIDER_LOCKOUT_SECONDS = 1800): a dead pass is
        # not re-struck in place.
        self.assertEqual(provider.dead_passes, 1)

    def test_three_strikes_on_the_head_before_the_second_rung_is_touched(self) -> None:
        seen: list[str] = []
        rungs = []
        for name in ("minimax_m31_flash", "nvidia_super", "nvidia_ultra"):
            rung = self._Down(name)
            original = rung.complete

            def complete(*args: object, _rung: Any = rung, _original: Any = original, **kwargs: object) -> ModelTurn:
                seen.append(_rung.name)
                return _original(*args, **kwargs)

            rung.complete = complete  # type: ignore[method-assign]
            rungs.append(rung)

        fallback = FallbackProvider(
            rungs,
            attempts_per_provider=3,
            attempt_waits=(0.0, 0.0),
            provider_block_seconds=300.0,
            dead_passes=1,
        )
        with self.assertRaisesRegex(Exception, "dead passes"):
            fallback.complete([], max_tokens=1, patient=True)
        # Grouped, in chain order: the whole first rung is spent before the second
        # is reached -- the owner's "трижды в первый, затем во второй".
        self.assertEqual(seen, ["minimax_m31_flash"] * 3 + ["nvidia_super"] * 3 + ["nvidia_ultra"] * 3)

    def test_the_whole_ladder_is_left_locked_after_its_last_strike(self) -> None:
        fallback = FallbackProvider(
            [self._Down("minimax_m31_flash"), self._Down("nvidia_super")],
            attempts_per_provider=3,
            attempt_waits=(0.0, 0.0),
            provider_block_seconds=300.0,
            dead_passes=1,
        )
        with self.assertRaisesRegex(Exception, "dead passes"):
            fallback.complete([], max_tokens=1, patient=True)
        # Every rung that spent its strikes sits in its own lock, which is what
        # "и уже затем останавливается надолго ждать" means at this layer.
        blocked = fallback._blocked_remaining()
        self.assertEqual(set(blocked), {"minimax_m31_flash", "nvidia_super"})
        self.assertGreaterEqual(min(blocked.values()), 299.0)


if __name__ == "__main__":
    unittest.main()
