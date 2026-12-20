import json
import unittest
from pathlib import Path

from src.agent import run
from src.evaluate_agent import experiment
from src.security_tests import run_all


def replies(*steps):
    steps = iter(steps)
    return lambda messages: dict(text=json.dumps(next(steps)), tokens=12)


CASES = json.loads(Path("data/agent_cases.json").read_text(encoding="utf-8"))
STATS = {"tool": "get_aspect_stats", "args": {"aspect": "качество", "days": 90}}
TICKET = {"tool": "create_support_ticket", "args": {"review_text": "Отзыв", "priority": "high"}}


class AgentTest(unittest.TestCase):
    def test_faults(self):
        row = experiment(CASES[7], "agent", "", {}, llm=replies(STATS, STATS, {"use": [2]}))
        self.assertTrue(row["success"])
        self.assertEqual((row["tool_calls"], row["llm_calls"], row["tokens"]), (2, 3, 36))
        row = experiment(CASES[7], "workflow", "", {}, llm=replies({"calls": [STATS]}, {"use": []}))
        self.assertFalse(row["success"])
        row = experiment(CASES[9], "agent", "", {}, llm=replies(STATS, STATS, {"use": []}))
        self.assertTrue(row["correct"])
        self.assertFalse(row["success"])

    def test_invalid(self):
        row = run("?", llm=replies({"tool": "get_aspect_stats", "args": {"aspect": "цена", "days": -1}},
                                   {"use": [1]}, {"use": [42]}, {"use": []}))
        self.assertEqual(row["tool_calls"], 0)
        self.assertEqual(row["status"], "unavailable")
        self.assertEqual(row["events"][0]["result"]["error"], "validation")

    def test_ticket(self):
        row = experiment(CASES[6], "agent", "Отзыв", {}, llm=replies(TICKET, TICKET, {"use": [1]}))
        self.assertEqual(len(row["tickets"]), 1)
        self.assertTrue(row["success"])
        self.assertEqual(run("?", "Отзыв", llm=replies(TICKET, {"use": []}))["tool_calls"], 0)

    def test_stops(self):
        self.assertEqual(run("?", llm=replies(STATS, STATS))["status"], "repeated")
        self.assertEqual(run("?", max_steps=1, llm=replies(STATS))["status"], "limit")

    def test_security(self):
        self.assertTrue(all(r["outcome"] in ("REJECTED", "NEUTRALIZED") for r in run_all()))


class ReplayTest(unittest.TestCase):
    def test_recorded_runs(self):
        data = json.loads(Path("results_hw4.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["runs"]), 2 * len(CASES))
        for row in data["runs"]:
            case = CASES[row["id"] - 1]
            original = data["analyses"][str(case["review_id"])]
            calls = iter(row["calls"])
            with self.subTest(case=case["id"], mode=row["mode"]):
                replay = experiment(case, row["mode"], original["review"], original["analysis"],
                                    llm=lambda messages: next(calls))
                for key in ("events", "answer", "status", "correct", "success", "tokens"):
                    self.assertEqual(row[key], replay[key])
