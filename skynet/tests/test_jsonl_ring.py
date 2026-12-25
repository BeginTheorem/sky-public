"""Contracts for the shared bounded JSONL ring behind runtime/verbose/probe logs."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skynet.core.jsonl_ring import JsonlRing
from skynet.core.runtime_log import RuntimeLog, verbose_write
from skynet.core.system_probe import SystemProbeLog


class JsonlRingTests(unittest.TestCase):
    def test_count_ring_keeps_the_newest_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ring.jsonl"
            ring = JsonlRing(path, max_records=3)
            for index in range(6):
                ring.write({"n": index})
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(line)["n"] for line in lines], [3, 4, 5])

    def test_byte_ring_keeps_a_suffix_that_fits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ring.jsonl"
            ring = JsonlRing(path, max_bytes=60)
            for index in range(6):
                ring.write({"n": index, "pad": "x" * 20})
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(lines), 1)
            self.assertLessEqual(sum(len(line.encode("utf-8")) + 1 for line in lines), 60)
            self.assertEqual(json.loads(lines[-1])["n"], 5)

    def test_backups_rotate_by_size_and_kinds_filter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime.jsonl"
            log = RuntimeLog(path, max_bytes=120, backups=2, kinds="keep")
            for index in range(8):
                log.write("keep", {"n": index, "pad": "x" * 20})
            log.write("drop", {"n": "never"})
            self.assertTrue(path.exists())
            self.assertTrue(path.with_name("runtime.jsonl.1").exists())
            self.assertTrue(path.with_name("runtime.jsonl.2").exists())
            combined = "".join(candidate.read_text(encoding="utf-8") for candidate in (path.with_name("runtime.jsonl.2"), path.with_name("runtime.jsonl.1"), path))
            self.assertNotIn("never", combined)
            self.assertIn('"kind":"keep"', combined)

    def test_redaction_and_private_mode_for_verbose_and_probe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "state.sqlite3"
            with patch.dict(os.environ, {"SKYNET_VERBOSE_PROVIDER": "1"}):
                verbose_write("provider_request", {"api_key": "sk-supersecret123456"}, base_path=base)
            verbose_path = Path(directory) / "verbose.jsonl"
            self.assertNotIn("sk-supersecret123456", verbose_path.read_text(encoding="utf-8"))
            self.assertEqual(stat.S_IMODE(verbose_path.stat().st_mode), 0o600)

            probe_path = Path(directory) / "probe.jsonl"
            probe = SystemProbeLog(probe_path, max_records=2)
            for index in range(3):
                probe.write({"n": index, "cmdline": "api_key=sk-supersecret123456"})
            lines = probe_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertNotIn("sk-supersecret123456", "\n".join(lines))
            self.assertEqual([json.loads(line)["n"] for line in lines], [1, 2])


if __name__ == "__main__":
    unittest.main()
