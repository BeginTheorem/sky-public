"""Per-request proxy routing: proxy URL parsing and SOCKS opener construction."""

from __future__ import annotations

import unittest
from unittest import mock

from skynet.core import proxy


class ProxyTests(unittest.TestCase):

    def test_empty_http_and_malformed_proxy_urls(self) -> None:
        self.assertEqual(proxy.opener_for_proxy(""), (None, ""))
        opener, scheme = proxy.opener_for_proxy("http://127.0.0.1:8080")
        self.assertEqual(scheme, "http")
        self.assertIsNotNone(opener)
        self.assertIsNotNone(proxy.opener_for_proxy("https://proxy.example:8443")[0])
        with self.assertRaises(ValueError):
            proxy.opener_for_proxy("socks5://:1080")
        with mock.patch.object(proxy, "HAS_SOCKS", False), self.assertRaises(RuntimeError):
            proxy.opener_for_proxy("socks5://127.0.0.1:1080")

    def test_socks_openers_for_each_scheme(self) -> None:
        opener, scheme = proxy.opener_for_proxy("socks5://127.0.0.1:1080")
        self.assertEqual(scheme, "socks5")
        self.assertIsNotNone(opener)
        opener4, scheme4 = proxy.opener_for_proxy("socks4://127.0.0.1")
        self.assertEqual(scheme4, "socks4")
        self.assertIsNotNone(opener4)
        direct = proxy.socks_opener(proxy.SOCKS5, "127.0.0.1", 1080)
        self.assertTrue(hasattr(direct, "open"))


if __name__ == "__main__":
    unittest.main()
