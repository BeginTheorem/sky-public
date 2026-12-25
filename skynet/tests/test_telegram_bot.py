import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import Mock, patch

from skynet.clients.telegram.bot import (
    PrivateBot,
    TelegramAPI,
    TelegramRateLimitError,
)


class FakeAPI:
    def __init__(self):
        self.sent: list[tuple[int, str, dict]] = []
        self.calls: list[tuple[str, dict]] = []

    def send(self, chat_id, text, markup=None, **kwargs):
        if markup is not None:
            kwargs["reply_markup"] = markup
        self.sent.append((chat_id, text, kwargs))

    def answer_callback(self, callback_id, text):
        self.calls.append(("answerCallbackQuery", {"callback_query_id": callback_id, "text": text}))

    def edit_message(self, chat_id, message_id, text, markup=None):
        payload = {"chat_id": chat_id, "message_id": message_id, "text": text}
        if markup is not None:
            payload["reply_markup"] = markup
        self.calls.append(("editMessageText", payload))
        return True

    def call(self, method, params=None):
        self.calls.append((method, params or {}))
        return {"ok": True, "result": True}


class TelegramBotTests(unittest.TestCase):

    def test_authorization_requires_both_user_and_chat(self):
        with tempfile.TemporaryDirectory() as directory:
            bot = PrivateBot(cast(TelegramAPI, FakeAPI()), Path(directory) / "state.sqlite3", 7, 8, "skynet.service")
            self.assertTrue(bot.authorized({"message": {"from": {"id": 7}, "chat": {"id": 8}}}))
            self.assertFalse(bot.authorized({"message": {"from": {"id": 7}, "chat": {"id": 9}}}))
            self.assertFalse(bot.authorized({"message": {"from": {"id": 9}, "chat": {"id": 8}}}))

    def test_unauthorized_update_does_not_reply_or_execute(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as directory:
            bot = PrivateBot(cast(TelegramAPI, api), Path(directory) / "state.sqlite3", 7, 8, "skynet.service")
            with patch("skynet.clients.telegram.bot.subprocess.run") as run:
                bot.process({"update_id": 1, "message": {"from": {"id": 9}, "chat": {"id": 8}, "text": "/stop"}})
        self.assertEqual(api.sent, [])
        run.assert_not_called()



    def test_callback_is_checked_and_confirmation_is_executed(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as directory:
            bot = PrivateBot(cast(TelegramAPI, api), Path(directory) / "state.sqlite3", 7, 8, "skynet.service")
            with patch("skynet.clients.telegram.bot.subprocess.run") as run:
                run.side_effect = [Mock(returncode=0, stdout="ok", stderr=""), Mock(returncode=0, stdout="active", stderr="")]
                bot.process({"callback_query": {"id": "cb", "from": {"id": 7}, "message": {"chat": {"id": 8}}, "data": "confirm:restart"}})
        self.assertEqual(api.calls[0][0], "answerCallbackQuery")
        self.assertEqual(run.call_args_list[0].args[0], ["systemctl", "--user", "restart", "skynet.service"])












class TelegramOwnerChannelTests(unittest.TestCase):
    def _bot(self, api, directory):
        return PrivateBot(cast(TelegramAPI, api), Path(directory) / "state.sqlite3", 7, 8, "skynet.service")

    def test_cold_start_confirms_backlog_without_executing_it(self):
        """A command left in the backlog must not run after a cold start.

        With no offset file (fresh deploy, purge, state reset) Telegram replays
        every pending update, so a queued ``/stop`` would stop the service seconds
        after it comes up. The first poll must confirm the backlog and resume past
        it instead of executing it.
        """
        with tempfile.TemporaryDirectory() as directory:
            api = FakeAPI()
            bot = self._bot(api, directory)
            offset_path = Path(directory) / "telegram-offset.json"
            bot.offset_path = offset_path
            stale = {"update_id": 77, "message": {"from": {"id": 7}, "chat": {"id": 8}, "text": "/stop"}}
            polls: list[dict] = []

            def fake_call(method, params=None):
                api.calls.append((method, params or {}))
                if method == "getMe":
                    return {"ok": True, "result": True}
                if method == "getUpdates":
                    polls.append(params or {})
                    if len(polls) == 1:
                        return {"ok": True, "result": [stale]}
                    bot.request_stop()
                    return {"ok": True, "result": []}
                return {"ok": True, "result": True}

            api.call = fake_call
            with patch.object(bot, "execute") as execute:
                bot.run()

            self.assertEqual(polls[0].get("offset"), -1)  # drain the backlog, don't deliver it
            execute.assert_not_called()
            self.assertEqual(polls[1].get("offset"), 78)  # resume past the stale update
            self.assertEqual(bot.load_number(offset_path), 78)




    def test_unauthorized_cannot_read_status_alerts_metrics(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as directory:
            bot = PrivateBot(cast(TelegramAPI, api), Path(directory) / "state.sqlite3", 7, 8, "skynet.service")
            with patch.object(bot, "send_card") as send_card, patch.object(bot, "send_metrics") as send_metrics, patch.object(
                bot, "send_alerts"
            ) as send_alerts:
                for update_id, text in enumerate(("/status", "/alerts", "/metrics"), start=10):
                    bot.process({"update_id": update_id, "message": {"from": {"id": 9}, "chat": {"id": 8}, "text": text}})
        send_card.assert_not_called()
        send_metrics.assert_not_called()
        send_alerts.assert_not_called()

    def test_offset_write_is_atomic_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telegram-offset.json"
            bot = self._bot(FakeAPI(), directory)
            bot.save_number(path, 5)
            with patch("skynet.clients.telegram.bot.os.replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
                bot.save_number(path, 9)
            self.assertEqual(bot.load_number(path), 5)
            self.assertEqual(list(Path(directory).glob("*.tmp-*")), [])

    def test_duplicate_update_id_is_not_processed_twice(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as directory:
            bot = self._bot(api, directory)
            update = {"update_id": 11, "message": {"from": {"id": 7}, "chat": {"id": 8}, "text": "/help"}}
            with patch.object(bot, "execute") as execute:
                bot.process(update)
                bot.process(update)
            self.assertEqual(execute.call_count, 1)

    def test_seen_update_ids_survive_a_restart(self):
        api = FakeAPI()
        update = {"update_id": 31, "message": {"from": {"id": 7}, "chat": {"id": 8}, "text": "/help"}}
        with tempfile.TemporaryDirectory() as directory:
            first = self._bot(api, directory)
            with patch.object(first, "execute") as execute:
                first.process(update)
            second = self._bot(api, directory)
            with patch.object(second, "execute") as execute:
                second.process(update)
            self.assertEqual(execute.call_count, 0, "a durable seen ring must ignore a replayed update after restart")





    def test_answer_rejects_an_ambiguous_prefix_without_consuming(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as directory:
            bot = self._bot(api, directory)
            store = bot.store()
            first = store.ask_question("первый вопрос")
            second = store.ask_question("второй вопрос")
            store.connection.execute("UPDATE user_questions SET question_id='abcd0001-0000-0000-0000-000000000000' WHERE question_id=?", (first,))
            store.connection.execute("UPDATE user_questions SET question_id='abcd0002-0000-0000-0000-000000000000' WHERE question_id=?", (second,))
            bot.handle_answer(8, "abcd общий ответ")
            self.assertIn("неоднозначен", api.sent[-1][1])
            self.assertIsNone(store.answer_for("abcd0001-0000-0000-0000-000000000000"))
            self.assertIsNone(store.answer_for("abcd0002-0000-0000-0000-000000000000"))
            self.assertEqual(len(store.open_questions()), 2)
            store.close()



    def test_reply_to_single_open_question_records_answer(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as directory:
            bot = self._bot(api, directory)
            store = bot.store()
            question = store.ask_question("единственный вопрос")
            bot.process({
                "update_id": 21,
                "message": {
                    "from": {"id": 7},
                    "chat": {"id": 8},
                    "text": "мой ответ",
                    "reply_to_message": {"message_id": 5},
                },
            })
            self.assertEqual(api.sent, [])
            answered = store.answer_for(question)
            self.assertIsNotNone(answered)
            assert answered is not None
            self.assertEqual(answered["answer"], "мой ответ")
            kinds = [
                row[0]
                for row in store.connection.execute("SELECT kind FROM inbox ORDER BY rowid").fetchall()
            ]
            self.assertIn("user_message", kinds)
            self.assertIn("user_answer", kinds)
            store.close()




class PollingAndWorkerTests(unittest.TestCase):
    def _bot(self, api, directory):
        return PrivateBot(cast(TelegramAPI, api), Path(directory) / "state.sqlite3", 7, 8, "skynet.service")

    def test_the_poll_loop_enqueues_commands_without_running_them_inline(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as directory:
            bot = self._bot(api, directory)
            started = threading.Event()
            release = threading.Event()
            polls: list[dict] = []
            update = {"update_id": 41, "message": {"from": {"id": 7}, "chat": {"id": 8}, "text": "/status"}}

            def fake_call(method, params=None):
                if method == "getMe":
                    return {"ok": True, "result": True}
                if method == "getUpdates":
                    polls.append(params or {})
                    if len(polls) == 1:
                        return {"ok": True, "result": [update]}
                    bot.request_stop()
                    return {"ok": True, "result": []}
                return {"ok": True, "result": True}

            api.call = fake_call
            # Existing offset: a cold start would confirm the backlog instead.
            bot.save_number(bot.offset_path, 41)

            def slow_execute(chat_id, command, argument):
                started.set()
                release.wait(5)

            with patch.object(bot, "execute", side_effect=slow_execute):
                runner = threading.Thread(target=bot.run)
                runner.start()
                self.assertTrue(started.wait(3), "the worker should start running the command")
                runner.join(timeout=3)
                self.assertFalse(runner.is_alive(), "the poll loop must not wait for a slow command")
                self.assertEqual(
                    bot.load_number(bot.offset_path), 41,
                    "the offset must not confirm a command that has not finished executing",
                )
                release.set()
                runner.join(timeout=2)
                deadline = time.monotonic() + 3
                while bot.load_number(bot.offset_path) != 42 and time.monotonic() < deadline:
                    time.sleep(0.01)
            self.assertEqual(bot.load_number(bot.offset_path), 42)

    def test_rate_limited_command_is_retried_and_not_lost_to_dedup(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as directory:
            bot = self._bot(api, directory)
            bot.offset_path = Path(directory) / "telegram-offset.json"
            attempts: list[int] = []
            update = {"update_id": 51, "message": {"from": {"id": 7}, "chat": {"id": 8}, "text": "/status"}}

            def limited_execute(chat_id, command, argument):
                attempts.append(1)
                if len(attempts) == 1:
                    raise TelegramRateLimitError(0.01)

            with patch.object(bot, "execute", side_effect=limited_execute):
                bot._start_worker()
                bot._commands.put(update)
                deadline = time.monotonic() + 3
                while len(attempts) < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                bot.request_stop()
                assert bot._worker is not None
                bot._worker.join(timeout=2)
            self.assertEqual(len(attempts), 2, "the rate-limited command must be retried, not dropped as a duplicate")
            self.assertTrue(bot._is_seen(51))
            self.assertEqual(bot.load_number(bot.offset_path), 52)

    def test_a_crash_before_execution_replays_the_update(self):
        api = FakeAPI()
        update = {"update_id": 61, "message": {"from": {"id": 7}, "chat": {"id": 8}, "text": "/help"}}
        with tempfile.TemporaryDirectory() as directory:
            first = self._bot(api, directory)
            with patch.object(first, "execute", side_effect=TelegramRateLimitError(0.01)), self.assertRaises(TelegramRateLimitError):
                first.process(update)
            self.assertFalse(first._is_seen(61), "an interrupted command must not be marked as completed")
            second = self._bot(api, directory)
            with patch.object(second, "execute") as execute:
                second.process(update)
            self.assertEqual(execute.call_count, 1, "after a restart the unexecuted update runs again")

    def test_the_worker_keeps_order_and_survives_a_failing_command(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as directory:
            bot = self._bot(api, directory)
            seen: list[tuple[str, int]] = []

            def process(update):
                number = int(update["update_id"])
                seen.append((threading.current_thread().name, number))
                if number == 2:
                    raise RuntimeError("boom")

            with patch.object(bot, "process", side_effect=process), patch.object(bot, "_notify_failure") as notify:
                bot._start_worker()
                for update in [{"update_id": n} for n in (1, 2, 3)]:
                    bot._commands.put(update)
                deadline = time.monotonic() + 3
                while len(seen) < 3 and time.monotonic() < deadline:
                    time.sleep(0.01)
                bot.request_stop()
                assert bot._worker is not None
                bot._worker.join(timeout=2)
            self.assertEqual([number for _, number in seen], [1, 2, 3])
            self.assertTrue(all(name == "skynet-telegram-commands" for name, _ in seen))
            notify.assert_called_once()

    def test_a_proxied_call_does_not_patch_the_global_socket_factory(self):
        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def read(self):
                return b'{"ok": true, "result": {"id": 1}}'

        class _Opener:
            def __init__(self):
                self.requests = 0

            def open(self, req, timeout=0):
                self.requests += 1
                return _Response()

        opener = _Opener()
        api = TelegramAPI("123:test", "socks5://127.0.0.1:9050")
        with (
            patch("skynet.clients.telegram.bot.opener_for_proxy", return_value=(opener, "socks5")) as build,
            patch("socks.set_default_proxy", side_effect=AssertionError("global socket patch")),
        ):
            self.assertEqual(api.call("getMe")["result"]["id"], 1)
        build.assert_called_once_with("socks5://127.0.0.1:9050")
        self.assertEqual(opener.requests, 1)
        with self.assertRaises(ValueError):
            TelegramAPI("123:test", "127.0.0.1:9050").call("getMe")


class ReceiptEmojiTests(unittest.TestCase):
    pass


class ReceiptLedgerTests(unittest.TestCase):
    """The read-upgrade ledger is bounded; a refused reaction cannot storm."""

    def _bot_with_read_event(self, api, directory, event_id="evt-1"):
        bot = PrivateBot(cast(TelegramAPI, api), Path(directory) / "state.sqlite3", 7, 8, "skynet.service")
        bot._receipts[101] = event_id
        bot._receipt_order.append(101)
        bot.store().append_event("inbox_delivered_in_run", {"event_ids": [event_id]})
        return bot

    @staticmethod
    def _reaction_calls(api):
        return [call for call in api.calls if call[0] == "setMessageReaction"]








class TelegramInterfaceTests(unittest.TestCase):
    """Buttons: the callback grammar, the answers they carry, and the cards that hold them."""

    def _bot(self, api, directory):
        return PrivateBot(cast(TelegramAPI, api), Path(directory) / "state.sqlite3", 7, 8, "skynet.service")

    def _callback(self, data, *, message_id=11, text="🔐 Запрос root-доступа", user=7, chat=8):
        return {
            "callback_query": {
                "id": "cb1",
                "from": {"id": user},
                "message": {"message_id": message_id, "chat": {"id": chat}, "text": text},
                "data": data,
            }
        }




    def test_a_closed_question_cannot_be_answered_twice(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as directory:
            bot = self._bot(api, directory)
            question_id = bot.store().ask_question("Разрешить root?", options=["Разрешить"], ttl_seconds=900)
            bot.store().answer_question(question_id, "Запретить", source="telegram")
            bot.process(self._callback(f"q:{question_id[:8]}:0"))
        self.assertEqual([name for name, _ in api.calls], ["answerCallbackQuery"])
        self.assertEqual(api.calls[0][1]["text"], "Вопрос уже закрыт")

    def test_unauthorized_callback_does_nothing(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as directory:
            bot = self._bot(api, directory)
            bot.process(self._callback("ui:status", user=9))
        self.assertEqual(api.calls, [])
        self.assertEqual(api.sent, [])








