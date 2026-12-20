import json
from pathlib import Path

from src.assistant import ask
from src.generation import generate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/demo_session.json"


def main():
    if OUT.exists():
        print("Запись уже существует.", OUT.name)
        return
    from src.workflow import analyze_workflow

    cases = json.loads((ROOT / "data/test_cases.json").read_text(encoding="utf-8"))
    review = next(c["text"] for c in cases if c["id"] == 5)
    analysis, tokens, report = analyze_workflow(review, mode="a")
    if report.final_status != "ok":
        raise RuntimeError("Не удалось извлечь аспекты.")
    print("Тональность", analysis.overall_sentiment, flush=True)
    data = dict(review=review, analysis=analysis.model_dump(), tokens=tokens, turns=[])
    questions = [
        "Покажи статистику доставки за 30 дней. Если есть негативные упоминания, также проверь по регламенту магазина, при каком опоздании курьера надо обращаться в логистику.",
        "А сколько рублей компенсации полагается за такое опоздание по регламенту магазина?",
    ]
    history = []
    for question in questions:
        calls = []

        def record(messages):
            response = generate(messages)
            calls.append(response)
            return response

        context = dict(analysis.model_dump(), recent_dialog=history[-3:])
        result = ask(question, review, context, llm=record)
        if result["status"] == "llm_error":
            raise RuntimeError("Модель недоступна.")
        print([event["tool"] for event in result["events"]], result["answer"], flush=True)
        history.append(dict(question=question, answer=result["answer"]))
        data["turns"].append(dict(question=question, calls=calls, events=result["events"],
                                  answer=result["answer"], latency_s=result["latency_s"]))
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Готово.", OUT.name)


if __name__ == "__main__":
    main()
