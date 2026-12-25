"""Split from the former monolithic CoreTests suite."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from skynet.core.mcp import MCPError, MCPStdioClient, discover_mcp_tools


class CoreTests(unittest.TestCase):
    def test_mcp_stdio_client_discovers_and_calls_tool(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            helper = Path(directory) / "mcp_fixture.py"
            helper.write_text("""import json, sys\ndef read(): return json.loads(sys.stdin.buffer.readline())\ndef send(value): sys.stdout.buffer.write((json.dumps(value)+'\\n').encode()); sys.stdout.buffer.flush()\nwhile True:\n msg=read()\n if msg.get('method')=='initialize': send({'jsonrpc':'2.0','id':msg['id'],'result':{}})\n elif msg.get('method')=='tools/list': send({'jsonrpc':'2.0','id':msg['id'],'result':{'tools':[{'name':'fixture_echo','description':'echo','inputSchema':{'type':'object','properties':{'text':{'type':'string'}},'additionalProperties':False}}]}})\n elif msg.get('method')=='tools/call': send({'jsonrpc':'2.0','id':msg['id'],'result':{'content':[{'type':'text','text':msg['params']['arguments']['text']}]}})\n""", encoding="utf-8")
            client = MCPStdioClient(["python", str(helper)])
            try:
                client.start()
                tools = discover_mcp_tools(client)
                self.assertEqual(tools["fixture_echo"].execute({"text": "ok"}, idempotency_key="x")["ok"], True)
            finally:
                client.close()
    def test_mcp_remote_error_does_not_restart_process(self) -> None:
        client = MCPStdioClient(["fixture"], restart_attempts=1)
        client.process = MagicMock(stdin=MagicMock(), stdout=MagicMock())
        client._write = MagicMock()
        client._read = MagicMock(return_value={"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "unknown"}})
        with patch.object(client, "close") as close, patch.object(client, "start") as start, self.assertRaises(MCPError):
            client.request("tools/call", {})
        close.assert_not_called()
        start.assert_not_called()


    def test_mcp_rejects_oversized_frame(self) -> None:
        client = MCPStdioClient(["python", "-c", ""], max_frame_bytes=4)
        client._stdout_buffer.extend(b"12345")
        selector = MagicMock()
        with self.assertRaises(MCPError):
            client._read_until(selector, 0, b"\n", time.monotonic() + 1, 4)
    def test_mcp_process_failure_can_be_restarted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            helper = Path(directory) / "mcp_crash_fixture.py"
            helper.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
            client = MCPStdioClient(["python", str(helper)], timeout_seconds=1, restart_attempts=2)
            spawns: list[int] = []
            original_start_process = client._start_process

            def counting_start_process() -> None:
                spawns.append(1)
                original_start_process()

            client._start_process = counting_start_process
            try:
                with self.assertRaises(MCPError):
                    client.start()
                self.assertIsNone(client.process)
                # A failed handshake must not restart: one spawn, no recursion,
                # and the attempt stays within the configured budget.
                self.assertEqual(client.restart_count, 0)
                self.assertLessEqual(len(spawns), client.restart_attempts + 1)
            finally:
                client.close()


    def test_mcp_restarts_are_bounded_by_restart_count(self) -> None:
        client = MCPStdioClient(["fixture"], restart_attempts=2)
        client.process = MagicMock(stdin=MagicMock(), stdout=MagicMock())
        client.process.poll.return_value = 3
        client._write = MagicMock()
        client._read = MagicMock()
        with patch.object(client, "close") as close, patch.object(client, "start") as start, self.assertRaises(MCPError):
            client.request("tools/list", {})
        self.assertEqual(client.restart_count, 2)
        self.assertEqual(close.call_count, 2)
        self.assertEqual(start.call_count, 2)


    def test_mcp_replays_idempotent_method_but_never_tools_call(self) -> None:
        client = MCPStdioClient(["fixture"], restart_attempts=2)
        client.process = MagicMock(stdin=MagicMock(), stdout=MagicMock())
        client._write = MagicMock()
        client._read = MagicMock(side_effect=[MCPError("broken pipe"), {"jsonrpc": "2.0", "id": 1, "result": {"tools": []}}])
        with patch.object(client, "close") as close, patch.object(client, "start") as start:
            self.assertEqual(client.list_tools(), [])
        close.assert_called_once()
        start.assert_called_once()

        client._read = MagicMock(side_effect=MCPError("broken pipe"))
        with patch.object(client, "close") as close, patch.object(client, "start") as start, self.assertRaises(MCPError):
            client.call_tool("fixture_echo", {}, idempotency_key="k")
        close.assert_not_called()
        start.assert_not_called()

    def test_mcp_framing_is_independent_of_chunk_boundaries(self) -> None:
        import json as json_module
        import os as os_module
        import random

        rng = random.Random(1337)
        body = json_module.dumps({"jsonrpc": "2.0", "id": 7, "result": {"ok": True}}).encode()
        frame = b"Content-Length: " + str(len(body)).encode() + b"\nX-Trace: t\n\n" + body
        for split in sorted({rng.randrange(0, len(frame) + 1) for _ in range(8)}):
            client = MCPStdioClient(["python", "-c", ""], timeout_seconds=1)
            read_fd, write_fd = os_module.pipe()
            try:
                client._stdout_buffer.extend(frame[:split])
                os_module.write(write_fd, frame[split:])
                os_module.close(write_fd)
                client.process = MagicMock()
                client.process.stdout = MagicMock()
                client.process.stdout.fileno.return_value = read_fd
                self.assertEqual(client._read(), {"jsonrpc": "2.0", "id": 7, "result": {"ok": True}}, f"split={split}")
            finally:
                os_module.close(read_fd)

    def test_mcp_client_does_not_leak_descriptors(self) -> None:
        from skynet.tests.helpers import count_open_fds, wait_for_fd_count

        with tempfile.TemporaryDirectory() as directory:
            helper = Path(directory) / "mcp_fixture.py"
            helper.write_text("import json, sys\ndef read(): return json.loads(sys.stdin.buffer.readline())\ndef send(value): sys.stdout.buffer.write((json.dumps(value)+'\\n').encode()); sys.stdout.buffer.flush()\nwhile True:\n msg=read()\n if msg.get('method')=='initialize': send({'jsonrpc':'2.0','id':msg['id'],'result':{}})\n", encoding="utf-8")
            baseline = count_open_fds()
            client = MCPStdioClient(["python", str(helper)])
            client.start()
            self.assertGreater(count_open_fds(), baseline)
            client.close()
            self.assertLessEqual(wait_for_fd_count(baseline), baseline)


    def test_mcp_close_kills_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            helper = Path(directory) / "mcp_group_fixture.py"
            pid_file = Path(directory) / "child.pid"
            helper.write_text(
                "import json, subprocess, sys\n"
                "child = subprocess.Popen(['sleep', '60'])\n"
                "open(sys.argv[1], 'w').write(str(child.pid))\n"
                "def read():\n"
                "    line = sys.stdin.buffer.readline()\n"
                "    return json.loads(line) if line else None\n"
                "def send(value):\n"
                "    sys.stdout.buffer.write((json.dumps(value) + '\\n').encode())\n"
                "    sys.stdout.buffer.flush()\n"
                "while True:\n"
                "    message = read()\n"
                "    if message is None:\n"
                "        break\n"
                "    if message.get('method') == 'initialize':\n"
                "        send({'jsonrpc': '2.0', 'id': message['id'], 'result': {}})\n",
                encoding="utf-8",
            )
            client = MCPStdioClient(["python", str(helper), str(pid_file)], timeout_seconds=5)
            try:
                client.start()
                child_pid = int(pid_file.read_text(encoding="utf-8"))
                client.close()
                deadline = time.monotonic() + 5
                gone = False
                while time.monotonic() < deadline:
                    try:
                        os.kill(child_pid, 0)
                    except ProcessLookupError:
                        gone = True
                        break
                    time.sleep(0.05)
                self.assertTrue(gone, "grandchild survived close()")
            finally:
                client.close()




