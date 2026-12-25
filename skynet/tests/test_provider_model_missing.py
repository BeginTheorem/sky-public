"""A rung whose deployment is missing from the account must not kill the ladder.

Measured live 2026-12-22: the ``nvidia_ultra`` rung answered HTTP 404 with
``Function '<uuid>': Not found for account '<id>'`` and ``Function id '<uuid>'
version 'null': Specified function in account '<id>' is not found``. A 404
classified as ``invalid_request`` -- chain-fatal -- so a missing rung ended the
episode while healthy rungs behind it were never tried. The 429
``free-models-per-day`` quota marker had the same classification gap.
"""

from __future__ import annotations

import unittest

from skynet.core.models import ModelTurn
from skynet.providers.errors import ProviderError
from skynet.providers.fallback import (
    FallbackProvider,
    is_chain_fatal,
)
from skynet.providers.openai_compatible import OpenAICompatibleProvider

NOT_FOUND_FOR_ACCOUNT = (
    '{"status":404,"title":"Not Found","detail":"Function '
    "'8c5526a6-7ce6-4d65-b5d6-62c72144cf15': Not found for account "
    "'Uhoy_kwjfq_O8fkoZ7YVGHIk7NB08nVvZK-t2UsVL1s'\"}"
)
SPECIFIED_FUNCTION_NOT_FOUND = (
    '{"status":404,"title":"Not Found","detail":"Function id '
    "'948fe171-ce7a-4332-8bc0-5e14e90259f9' version 'null': Specified function "
    "in account 'Uhoy_kwjfq_O8fkoZ7YVGHIk7NB08nVvZK-t2UsVL1s' is not found\"}"
)
FREE_MODELS_PER_DAY = '{"error":{"message":"free-models-per-day-high-balance","code":"rate_limit_exceeded"}}'


class ModelMissingClassificationTests(unittest.TestCase):
    def test_both_live_nvidia_404_bodies_are_model_missing(self) -> None:
        for body in (NOT_FOUND_FOR_ACCOUNT, SPECIFIED_FUNCTION_NOT_FOUND):
            with self.subTest(body=body):
                category, retryable, cooldown = OpenAICompatibleProvider._classify_status(404, body)
                self.assertEqual(category, "model_missing")
                self.assertFalse(retryable)
                self.assertEqual(cooldown, 0.0)

    def test_model_missing_is_not_chain_fatal(self) -> None:
        self.assertFalse(is_chain_fatal("model_missing", retryable=False))
        self.assertFalse(FallbackProvider._is_fatal(ProviderError("missing", category="model_missing", retryable=False)))



    def test_the_ladder_walks_past_a_missing_rung(self) -> None:
        class Missing:
            name = "nvidia_ultra"
            strikes = 0

            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                Missing.strikes += 1
                raise ProviderError("missing", category="model_missing", retryable=False)

        class Healthy:
            name = "minimax_m31_flash"

            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                return ModelTurn(text="healthy tail")

        fallback = FallbackProvider([Missing(), Healthy()])
        self.assertEqual(fallback.complete([], max_tokens=1).text, "healthy tail")
        self.assertEqual(fallback.complete([], max_tokens=1).text, "healthy tail")
        self.assertEqual(Missing.strikes, 1)



if __name__ == "__main__":
    unittest.main()
