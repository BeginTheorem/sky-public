"""The owner's provider switches, and what the heartbeat makes of them.

Owner decision 2026-10-16: the bot's ``/providers`` is the analogue of Hermes' ``models``
-- he flips one rung at a time from his phone, and the REAL change lands on the next
heartbeat, never under a run already in flight. Two files carry that: the desired state the
bot writes, and the applied state the reactor copies across at the top of a tick. The
context ceiling follows the class of the rung that now sits first (paid 700k, free 100k).
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skynet.providers import (
    active_chain_names,
    apply_provider_prefs,
    configured_provider_names,
    load_provider_prefs,
)

CHAIN = "openrouter_deepseek,openrouter_glm,nvidia_ultra,zai_glm47_flash"


class ProviderPrefsTestCase(unittest.TestCase):
    """Every case runs in a temp state dir, so no test can touch the live ledger."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.state = self.root / "state" / "skynet.sqlite3"
        self.state.parent.mkdir(parents=True, exist_ok=True)
        env = {
            "SKYNET_STATE": str(self.state),
            "SKYNET_PROVIDER_CHAIN": CHAIN,
            "SKYNET_MONEY_BOOST": "true",
            # The paid rungs are off by default (``_DEFAULT_ENABLED``): a chain that
            # carries them has to say so, exactly as the live env does.
            "OPENROUTER_ENABLED": "true",
        }
        patcher = patch.dict(os.environ, env, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("SKYNET_PROVIDER_PREFS", None)
        os.environ.pop("SKYNET_PROVIDER_APPLIED", None)
        # The live unit exports this at an ABSOLUTE path outside the temp root, and it
        # outranks the ``SKYNET_STATE`` above: inherited, the suite reads the owner's live
        # switch instead of its own chain, which reddened 8 cases in the service env.
        os.environ.pop("SKYNET_MONEY_BOOST_STATE", None)
        for key in ("SKYNET_PAID_CONTEXT_TOKENS", "SKYNET_FREE_CONTEXT_TOKENS", "SKYNET_PAID_CONTEXT_CHARS", "SKYNET_FREE_CONTEXT_CHARS"):
            os.environ.pop(key, None)


class HermeticityTests(ProviderPrefsTestCase):
    """The suite decides its own money-boost; the owner's live switch never reaches it."""



class CeilingTests(ProviderPrefsTestCase):
    pass





class DesiredVersusAppliedTests(ProviderPrefsTestCase):






    def test_a_corrupt_prefs_file_is_an_empty_switch_not_a_crash(self) -> None:
        path = self.state.with_name("provider-prefs.json")
        path.write_text("{not json", encoding="utf-8")
        self.assertEqual(load_provider_prefs()["off"], [])
        self.assertEqual(active_chain_names(), configured_provider_names())

    def test_money_boost_off_still_parkes_the_paid_rungs(self) -> None:
        with patch.dict(os.environ, {"SKYNET_MONEY_BOOST": "false"}):
            apply_provider_prefs()
            live = active_chain_names()
        self.assertNotIn("openrouter_deepseek", live)
        self.assertNotIn("openrouter_glm", live)
        self.assertEqual(live[0], "nvidia_ultra")




if __name__ == "__main__":
    unittest.main()
