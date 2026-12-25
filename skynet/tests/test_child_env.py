"""Child shells must not inherit the agent's credentials."""

from __future__ import annotations

import unittest

from skynet.core.child_env import sanitized_child_env


class SanitizedChildEnvTest(unittest.TestCase):

    def test_credentials_and_the_skynet_namespace_are_removed(self) -> None:
        base = {
            "PATH": "/usr/bin",
            "HOME": "/home/" + "x",
            "LANG": "ru_RU.UTF-8",
            "LC_ALL": "ru_RU.UTF-8",
            "TZ": "UTC",
            "HTTPS_PROXY": "http://proxy:8080",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1/bus",
            "SKYNET_TELEGRAM_BOT_TOKEN": "fake",
            "SKYNET_STATE": "state/skynet.sqlite3",
            "OPENROUTER_API_KEY": "fake",
            "NVIDIA_API_KEY": "fake",
            "GITHUB_TOKEN": "fake",
            "AWS_SECRET_ACCESS_KEY": "fake",
            "DB_PASSWORD": "fake",
        }
        env = sanitized_child_env(base)
        for removed in (
            "SKYNET_TELEGRAM_BOT_TOKEN",
            "SKYNET_STATE",
            "OPENROUTER_API_KEY",
            "NVIDIA_API_KEY",
            "GITHUB_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "DB_PASSWORD",
        ):
            self.assertNotIn(removed, env)
        for kept in ("PATH", "HOME", "LANG", "LC_ALL", "TZ", "HTTPS_PROXY", "DBUS_SESSION_BUS_ADDRESS"):
            self.assertIn(kept, env)


if __name__ == "__main__":
    unittest.main()
