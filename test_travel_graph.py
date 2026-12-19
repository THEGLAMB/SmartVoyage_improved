"""在 SmartVoyage 目录执行 python -m unittest -v test_travel_graph，无需数据库或 API Key。"""
import unittest
from contextlib import nullcontext
from threading import Barrier
from unittest.mock import Mock
from types import SimpleNamespace

from chatservice import ChatService
from utils.chat_models import TaskPlan, ReactDecision


def plan(*steps):
    return TaskPlan(mode="dependent", steps=[
        dict(id=key, intent="train", agent="TicketAssistant", instruction=key,
             depends_on=deps, operation="booking" if key.startswith("book") else "query")
        for key, deps in steps])


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.db = {}
        self.memory = Mock(user_id="test", session_id="session")
        self.memory.get_task_context.side_effect = self.db.get
        self.memory.get_messages.return_value = []
        self.memory.get_preferences.return_value = {}

        def save(key, data, status=None, **kw):
            row = self.db.setdefault(key, {"context": {}})
            row["context"].update(data)
            if status:
                row["status"] = status

        self.memory.update_task_context.side_effect = save
        self.registry = Mock()
        self.registry.call.return_value = {"status": "completed", "text": "ok"}
        self.restart()

    def restart(self):
        model = Mock()
        model.invoke.return_value = SimpleNamespace(content="summary")
        self.s = ChatService("test", "session", config=SimpleNamespace(chat_max_react_steps=1),
                             memory=self.memory, registry=self.registry, model=model)
        self.s._session_lock = nullcontext
        self.s._decide = Mock(side_effect=lambda step, *_: ReactDecision(
            action="call_agent", instruction=step.instruction))

    def test_direct(self):
        self.assertEqual(self.s.chat("你好")["status"], "completed")
        self.registry.call.assert_not_called()

    def test_parallel_and_join(self):
        barrier = Barrier(2, timeout=4)
        def call(_, message, cid):
            if '"join"' not in message:
                barrier.wait()
            return {"status": "completed", "text": "ok"}
        self.registry.call.side_effect = call
        self.s._plan = lambda _: plan(("a", []), ("b", []), ("join", ["a", "b"]))
        result = self.s.chat("parallel")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(set(self.s._decide.call_args.args[2]), {"a", "b"})
        self.assertEqual(self.registry.call.call_count, 3)

    def test_blocked(self):
        self.s._plan = lambda _: plan(("a", []), ("b", ["a"]), ("book", ["b"]))
        self.registry.call.return_value = {"status": "failed", "text": "error"}
        result = self.s.chat("blocked")
        self.assertEqual(result["steps"]["book"]["status"], "blocked")
        self.assertEqual(self.registry.call.call_count, 1)

    def test_confirmation(self):
        self.s._plan = lambda _: plan(("search", []), ("book", ["search"]))
        result = self.s.chat("order")
        self.assertEqual(result["status"], "needs_input")
        self.assertEqual(self.registry.call.call_count, 1)
        self.restart()
        command = self.s.latest["pending"]["command"]
        result = self.s.chat(command)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.s.chat(command,request_id=result["request_id"]), result)
        self.assertEqual(self.s.chat(command)["status"], "needs_input")
        self.assertEqual(self.registry.call.call_count, 2)

    def test_cancel(self):
        self.s._plan = lambda _: plan(("book", []))
        self.s.chat("order")
        self.assertIn("已取消", self.s.ask("取消预订"))
        self.registry.call.assert_not_called()

    def test_expired(self):
        self.s._plan = lambda _: plan(("book", []))
        self.s.chat("order")
        self.restart()
        pending = self.s.latest["pending"]
        pending["expires"] = 0
        self.assertIn("过期", self.s.ask(pending["command"]))
        self.registry.call.assert_not_called()

