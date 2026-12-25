"""The asynchronous owner dialogue: durable questions and outbound messages."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from skynet.core.dialogue import AskUserTool, ChatTool, SendMessageToUserTool
from skynet.core.store import StateStore


class DialogueTests(unittest.TestCase):
    def _store(self, directory: str) -> StateStore:
        return StateStore(Path(directory) / "state.sqlite3")

    def test_asking_persists_and_queues_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = self._store(directory)
            result = AskUserTool(store).execute(
                {"question": "Prefer openrouter or ollama?", "options": ["openrouter", "ollama"]}, idempotency_key="k"
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["state"], "queued")
            # Durable before anything else: a question that only lives in a
            # prompt is lost when the run is interrupted.
            self.assertEqual(len(store.open_questions()), 1)
            kinds = [row[0] for row in store.connection.execute("SELECT kind FROM outbox")]
            self.assertEqual(kinds, ["user_question"])
            self.assertEqual(
                store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='question_asked'").fetchone()[0], 1
            )
            store.close()

    def test_an_answer_closes_the_question_and_is_readable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = self._store(directory)
            question_id = store.ask_question("Which host?", run_id="run-1")
            self.assertEqual(store.open_questions()[0]["question"], "Which host?")
            self.assertTrue(store.answer_question(question_id, "203.0.113.7", source="telegram"))
            self.assertEqual(store.open_questions(), [])
            row = store.connection.execute(
                "SELECT answer, source FROM user_questions WHERE question_id=?", (question_id,)
            ).fetchone()
            self.assertEqual((row["answer"], row["source"]), ("203.0.113.7", "telegram"))
            # Answering twice is refused, not silently overwritten.
            self.assertFalse(store.answer_question(question_id, "something else"))
            self.assertEqual(
                store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='question_answered'").fetchone()[0], 1
            )
            store.close()




    def test_sending_a_message_queues_it_without_a_reply(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = self._store(directory)
            result = SendMessageToUserTool(store).execute(
                {"message": "Promotion accepted", "severity": "warning"}, idempotency_key="k"
            )
            self.assertTrue(result["ok"])
            self.assertEqual(
                store.connection.execute("SELECT kind FROM outbox").fetchone()[0], "agent_message"
            )
            self.assertEqual(store.open_questions(), [])
            store.close()

    def test_replayed_message_call_does_not_queue_a_second_owner_message(self) -> None:
        """A crash between the outbox write and the effect commit must not duplicate.

        `react.py` writes `capability_effects` only after the tool returns, so the
        window between `add_outbox` and `record_effect` is real. On the resumed
        run the identical call is re-issued because no cached result exists; if
        the outbox row is keyed by a fresh uuid, a second owner message is queued
        and delivered. The call's effect key must be the row identity instead.
        Measured on a fresh store: 2 pending rows unpatched, 1 with the stable key
        (arXiv:2608.01710v1, semantic replay / durable token-independent state).
        """
        with tempfile.TemporaryDirectory() as directory:
            store = self._store(directory)
            tool = SendMessageToUserTool(store)
            effect_key = "run-a:7:call_1"
            first = tool.execute({"message": "still working", "severity": "info"}, idempotency_key=effect_key)
            # Simulated crash here: no `record_effect`, so the resumed run finds
            # no cached result and re-issues the identical call.
            self.assertIsNone(store.effect(effect_key))
            second = tool.execute({"message": "still working", "severity": "info"}, idempotency_key=effect_key)
            self.assertTrue(first["ok"])
            self.assertTrue(second["ok"])
            pending = [message for message in store.pending_outbox() if message["kind"] == "agent_message"]
            self.assertEqual(len(pending), 1, "one owner message per call identity, not one per issuance")
            self.assertEqual(pending[0]["payload"].get("idempotency_key"), effect_key)
            store.close()




    def test_chat_groups_history_by_the_agents_replies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = self._store(directory)
            store.add_inbox_event("m1", "user_message", {"text": "first"})
            store.add_outbox("agent_message", {"message": "answer one", "severity": "info"}, message_id="a1")
            store.add_inbox_event("m2", "user_message", {"text": "second"})
            # Consecutive agent turns are one block: the group boundary is the last one.
            store.add_outbox("agent_message", {"message": "answer two", "severity": "info"}, message_id="a2")
            store.add_outbox("user_question", {"question": "and then?", "question_id": "q1", "options": ["yes", "no"]}, message_id="q1")
            store.add_inbox_event("m3", "user_message", {"text": "third"})
            tool = ChatTool(store)
            newest = tool.execute({}, idempotency_key="chat-1")
            self.assertTrue(newest["ok"])
            self.assertEqual(newest["count"], 1)
            self.assertEqual(newest["new_messages"], 1)
            self.assertEqual([item["id"] for item in newest["groups"][0]["messages"]], ["m3"])
            self.assertFalse(newest["groups"][0]["closed"])
            previous = tool.execute({"groups": 2}, idempotency_key="chat-2")
            self.assertEqual(previous["count"], 2)
            self.assertTrue(previous["groups"][0]["closed"])
            self.assertEqual(
                [item["id"] for item in previous["groups"][0]["messages"]], ["m2", "a2", "q1"]
            )
            self.assertEqual(previous["groups"][0]["messages"][2]["options"], ["yes", "no"])
            self.assertEqual([item["id"] for item in previous["groups"][1]["messages"]], ["m3"])
            deeper = tool.execute({"groups": 3}, idempotency_key="chat-3")
            self.assertEqual([item["id"] for item in deeper["groups"][0]["messages"]], ["m1", "a1"])
            store.close()

    def test_chat_is_empty_after_a_reply_and_the_exchange_moves_to_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = self._store(directory)
            store.add_inbox_event("m1", "user_message", {"text": "hello"})
            store.add_outbox("agent_message", {"message": "hi", "severity": "info"}, message_id="a1")
            tool = ChatTool(store)
            current = tool.execute({}, idempotency_key="chat-1")
            # groups=1 is only new messages after the last reply: none, not the
            # last closed exchange.
            self.assertEqual(current["count"], 1)
            self.assertEqual(current["new_messages"], 0)
            self.assertEqual(current["groups"][0]["messages"], [])
            history = tool.execute({"groups": 2}, idempotency_key="chat-2")
            self.assertEqual([item["id"] for item in history["groups"][0]["messages"]], ["m1", "a1"])
            self.assertTrue(history["groups"][0]["closed"])
            self.assertEqual(history["groups"][1]["messages"], [])
            store.close()





class AlertReconciliationTests(unittest.TestCase):
    pass



class BlockingWaitTests(unittest.TestCase):
    def test_wait_returns_the_answer_when_the_owner_replies(self) -> None:
        import threading
        import time

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            store = StateStore(path)
            tool = AskUserTool(store)

            def answer_soon() -> None:
                # A separate connection: sqlite objects are bound to their thread.
                import sqlite3

                time.sleep(0.1)
                connection = sqlite3.connect(str(path), timeout=5.0)
                try:
                    connection.execute(
                        "UPDATE user_questions SET status='answered', answered_at='now', answer=?, source='telegram' "
                        "WHERE status='open'",
                        ("yes, prefer ollama",),
                    )
                    connection.commit()
                finally:
                    connection.close()

            thread = threading.Thread(target=answer_soon, daemon=True)
            thread.start()
            result = tool.execute(
                {"question": "Prefer ollama or openrouter?", "wait_seconds": 5},
                idempotency_key="wait",
            )
            thread.join(timeout=5)
            self.assertTrue(result["ok"])
            self.assertEqual(result["state"], "answered")
            self.assertEqual(result["answer"], "yes, prefer ollama")
            store.close()




    def test_stop_event_ends_a_wait_without_an_answer(self) -> None:
        import threading

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            tool = AskUserTool(store)
            tool.POLL_INTERVAL_SECONDS = 0.01
            stop = threading.Event()
            stop.set()
            tool.set_stop_event(stop)
            result = tool.execute({"question": "Anybody?", "wait_seconds": 5}, idempotency_key="stop")
            self.assertEqual(result["state"], "cancelled")
            self.assertEqual(len(store.open_questions()), 1)
            store.close()
