import json
import unittest
from pathlib import Path

from src.assistant import ask
from src.evaluate_rag import evaluate_answer, metrics
from src.rag import MODES, answer, get_index


def replies(*steps):
    steps = iter(steps)
    return lambda messages: dict(text=json.dumps(next(steps)), tokens=12)


class RAGTest(unittest.TestCase):
    def setUp(self):
        self.index = get_index()
        self.question = "Какие фото нужны по PKG-02?"
        self.claim = dict(text="Нужны фото пломбы и этикетки.", source="PKG-02",
                          quote="Нужны фото пломбы и этикетки.")

    def test_metadata(self):
        self.assertEqual(len(self.index.items), 21)
        for doc in self.index.items:
            self.assertIn(doc.text, (Path("data/kb") / doc.document).read_text(encoding="utf-8"))
        for mode in MODES:
            self.assertEqual(self.index.search(self.question, mode)[0].id, "PKG-02")

    def test_citations(self):
        items = self.index.search(self.question, "combined")
        for claim in [dict(self.claim, source="ZZZ-88"), dict(self.claim, quote="Достаточно одного снимка.")]:
            result = answer(self.question, items, replies({"claims": [claim]}))
            self.assertEqual(result["status"], "invalid")
        result = answer(self.question, items, replies({"claims": []}))
        self.assertEqual(result["status"], "refused")
        self.assertEqual(evaluate_answer(result, {}), {"refusal": 1})
        self.assertEqual(metrics([], {}), {})
        self.assertEqual(metrics(["A", "B"], {"B", "C"}), {"hit": 1, "recall": .5, "mrr": .5})

    def test_agent(self):
        result = ask("Проверь доставку и регламент", llm=replies(
            {"tool": "get_aspect_stats", "args": {"aspect": "доставка", "days": 30}},
            {"tool": "search_knowledge", "args": {"question": self.question}},
            {"claims": [self.claim]}, {"use": [1, 2]},
        ))
        self.assertEqual(result["llm_calls"], 4)
        self.assertEqual(result["tokens"], 48)
        self.assertIn("Упоминаний — 4", result["answer"])
        self.assertIn("PKG-02", result["answer"])

    def test_recorded_answers(self):
        cases = json.loads(Path("data/rag_cases.json").read_text(encoding="utf-8"))
        data = json.loads(Path("results_hw5.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["runs"]), len(cases) * len(MODES))
        for row in data["runs"]:
            case = cases[row["id"] - 1]
            record = data["answers"][row["response"]]
            with self.subTest(case=case["id"], mode=row["mode"]):
                items = self.index.search(case["question"], row["mode"])
                self.assertEqual([c.id for c in items], row["ids"])
                replay = answer(case["question"], items, llm=lambda messages: record["generation"])
                self.assertEqual(replay, record)
                scores = metrics(row["ids"], case["gold"]) | evaluate_answer(replay, case["gold"])
                for key, value in scores.items():
                    self.assertEqual(value, row[key])
