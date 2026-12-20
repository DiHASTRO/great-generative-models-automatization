import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from main import check_rules, demo, live, read
from src.models import ReviewAnalysis


class SessionTest(unittest.TestCase):
    def test_demo(self):
        output = io.StringIO()
        with redirect_stdout(output):
            demo()
        text = output.getvalue()
        self.assertIn("get_aspect_stats", text)
        self.assertIn("DLV-01", text)
        self.assertIn("Упоминаний — 4", text)
        self.assertIn("В регламентах нет ответа", text)

    def test_direct_check(self):
        data = read("results_hw5.json")
        row = next(r for r in data["runs"] if r["id"] == 1 and r["mode"] == "combined")
        record = data["answers"][row["response"]]["generation"]
        with redirect_stdout(io.StringIO()):
            text = check_rules("При каком опоздании курьера надо обращаться в логистику?", lambda _: record)
        self.assertIn("30 минут", text)
        self.assertIn("DLV-01", text)

    def test_history_and_ticket(self):
        source = read("results_hw4.json")["analyses"]["5"]
        report = SimpleNamespace(final_status="ok")
        analysis = ReviewAnalysis.model_validate(source["analysis"])
        workflow = SimpleNamespace(analyze_workflow=lambda *a, **k: (analysis, 1000, report))
        questions = iter([source["review"], "Проверь доставку", "/ticket high", "/ticket high", ""])
        received = []

        def ask(question, review, context, *, allow_ticket):
            received.append((allow_ticket, context["recent_dialog"]))
            events = []
            if allow_ticket:
                events.append(dict(id=1, step=1, tool="create_support_ticket", args={}, result={"ticket_id": 1}))
            return dict(answer="Готово", events=events, use=[1], llm_calls=2, tokens=1100, latency_s=2)

        with patch.dict("sys.modules", {"src.workflow": workflow}), patch("main.ask", ask), \
             patch("builtins.input", lambda _: next(questions)), redirect_stdout(io.StringIO()):
            live()
        self.assertEqual(received, [(False, []), (True, [{"question": "Проверь доставку", "answer": "Готово"}])])
