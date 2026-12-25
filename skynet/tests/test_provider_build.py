"""build_provider: every rung builder, flag gating and fallback config parsing."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from skynet.providers import PROVIDER_ALIASES, build_provider
from skynet.providers.errors import ProviderError
from skynet.providers.specs import ENABLE_FLAGS


def _all_enabled_env() -> dict[str, str]:
    env = {
        "SKYNET_PROVIDER_CHAIN": ",".join(sorted(set(PROVIDER_ALIASES.values()))),
        "OPENROUTER_API_KEY": "fake-key",
        "NVIDIA_API_KEY": "fake-key",
        "DEEPSEEK_API_KEY": "fake-key",
        "ZAI_API_KEY": "fake-key",
        "MISTRAL_API_KEY": "fake-key",
        "OLLAMA_API_KEYS": "fake-key",
    }
    for flags in ENABLE_FLAGS.values():
        for flag in flags:
            env[flag] = "true"
    return env


class ProviderBuildTests(unittest.TestCase):

    def test_every_configured_rung_is_constructed(self) -> None:
        with mock.patch.dict(os.environ, _all_enabled_env(), clear=True):
            provider = build_provider()
        names = {getattr(item, "name", "") for item in provider.providers}
        expected = {
            "ollama_gemma", "nvidia_deepseek", "nvidia_ultra", "nvidia_super", "nvidia_lightning",
            "nvidia_nano", "minimax_m31_flash", "qwen4_35b_a3b", "zai_glm47_flash", "zai_glm45_flash", "mistral_leanstral",
            "mistral_codestral", "muse_glimmer", "openrouter_deepseek", "openrouter_glm", "particle_free",
        }
        self.assertEqual(names, expected)

    def test_disabled_or_keyless_rungs_are_skipped_and_empty_chain_raises(self) -> None:
        env = _all_enabled_env()
        env["NEMOTRON_ULTRA_ENABLED"] = "false"
        env["OPENROUTER_ENABLED"] = "false"
        with mock.patch.dict(os.environ, env, clear=True):
            provider = build_provider()
        names = {getattr(item, "name", "") for item in provider.providers}
        self.assertNotIn("nvidia_ultra", names)
        self.assertNotIn("openrouter_deepseek", names)
        self.assertIn("ollama_gemma", names)
        with mock.patch.dict(os.environ, {"SKYNET_PROVIDER_CHAIN": "ollama_gemma,unknown_rung"}, clear=True), self.assertRaises(ProviderError):
            build_provider()
        with mock.patch.dict(os.environ, {"SKYNET_PROVIDER_CHAIN": " , "}, clear=True), self.assertRaises(ProviderError):
            build_provider()

    def test_legacy_ollama_key_and_loose_fallback_env_values(self) -> None:
        env = {
            "SKYNET_PROVIDER_CHAIN": "ollama,minimax",
            "SKYNET_LLM_API_KEY": "legacy-key",
            "NVIDIA_API_KEY": "fake-key",
            "SKYNET_PROVIDER_ATTEMPT_WAITS": "1, bad, -2, 3",
            "SKYNET_PROVIDER_STREAM_DEADLINE_SECONDS": "off",
            "SKYNET_PROVIDER_CALL_DEADLINE": "3600",
            "OLLAMA_ENABLED": "on",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            provider = build_provider()
        names = [getattr(item, "name", "") for item in provider.providers]
        self.assertEqual(names, ["ollama_gemma", "minimax_m31_flash"])
        self.assertIn(1.0, provider.attempt_waits)
        self.assertIn(3.0, provider.attempt_waits)
        self.assertEqual(provider.call_deadline_seconds, 3600.0)
        self.assertIsNone(provider.state_path)


if __name__ == "__main__":
    unittest.main()
