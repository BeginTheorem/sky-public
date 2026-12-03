"""How the WebUI binds and what it exposes, without a live archive.

The access boundary is the network: the server must default to loopback and only
leave it when told, so a missing configuration cannot accidentally expose the
organism's whole history to the WAN. These tests pin that default, the env
overrides, and that the served asset is the real interface.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skynet import webui


class BindingTests(unittest.TestCase):
    def test_default_host_is_loopback(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            args = webui._parser().parse_args([])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, webui.DEFAULT_PORT)

    def test_env_overrides_host_and_port(self) -> None:
        with patch.dict(os.environ, {"SKYNET_WEBUI_HOST": "203.0.113.8", "SKYNET_WEBUI_PORT": "9001"}, clear=True):
            args = webui._parser().parse_args([])
        self.assertEqual(args.host, "203.0.113.8")
        self.assertEqual(args.port, 9001)

    def test_explicit_arguments_win(self) -> None:
        args = webui._parser().parse_args(["--host", "10.0.0.5", "--port", "1234"])
        self.assertEqual((args.host, args.port), ("10.0.0.5", 1234))

    def test_build_server_binds_only_the_given_host(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            server = webui.build_server("127.0.0.1", 0, Path(directory) / "missing.sqlite3", "<html></html>")
            try:
                self.assertEqual(server.server_address[0], "127.0.0.1")
            finally:
                server.server_close()


class ArchivePathTests(unittest.TestCase):
    def test_default_sits_beside_the_state(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(webui.archive_path_for_state("/srv/skynet/state/skynet.sqlite3"), Path("/srv/skynet/state/sessions.sqlite3"))

    def test_env_override_wins(self) -> None:
        with patch.dict(os.environ, {"SKYNET_SESSION_ARCHIVE": "/tmp/custom.sqlite3"}, clear=True):
            self.assertEqual(webui.archive_path_for_state("/srv/skynet/state/skynet.sqlite3"), Path("/tmp/custom.sqlite3"))

    def test_off_value_falls_back_to_default(self) -> None:
        with patch.dict(os.environ, {"SKYNET_SESSION_ARCHIVE": "off"}, clear=True):
            self.assertEqual(webui.archive_path_for_state("/srv/skynet/state/skynet.sqlite3"), Path("/srv/skynet/state/sessions.sqlite3"))


class AssetTests(unittest.TestCase):
    def test_index_asset_is_the_interface(self) -> None:
        html = webui._load_index()
        self.assertIn("SkyNet", html)
        self.assertIn("/api/sessions", html)


if __name__ == "__main__":
    unittest.main()
