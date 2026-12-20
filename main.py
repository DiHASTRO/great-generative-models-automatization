import argparse
import json
from pathlib import Path

from src.assistant import ask
from src.generation import generate
from src.models import ReviewAnalysis
from src.rag import answer, get_index

ROOT = Path(__file__).resolve().parent
TONE = {"positive": "положительная", "negative": "отрицательная",
        "neutral": "нейтральная", "mixed": "смешанная"}


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def show_review(review, analysis):
    print(f"\nОтзыв покупателя\n«{review}»")
    print(f"\nТональность — {TONE[analysis.overall_sentiment]}")
    for aspect in analysis.aspects:
        print(f"  {aspect.name} — {TONE[aspect.sentiment]} · «{aspect.evidence}»")
    print(f"\nРезюме\n{analysis.summary}")
    print(f"\nПредложение модели до проверки регламента\n{analysis.business_recommendation}")


def show_result(result):
    if not result["events"]:
        print("  Агент не вызвал инструменты.")
    for event in result["events"]:
        status = event["result"].get("error") or event["result"].get("status", "ok")
        arguments = json.dumps(event["args"], ensure_ascii=False)
        print(f"  {event['step']}. {event['tool']} {arguments} → {status}")
    print(result["answer"])
    for event in result["events"]:
        if event["id"] in result["use"]:
            for claim in event["result"].get("claims", []):
                print(f"  {claim['source']} · «{claim['quote']}»")


def demo():
    session = read("data/demo_session.json")
    print("Review Analyzer · Демо с сохранёнными ответами DeepSeek")
    analysis = ReviewAnalysis.model_validate(session["analysis"])
    show_review(session["review"], analysis)
    history = []
    for turn in session["turns"]:
        question = turn["question"]
        print("\n" + question)
        context = dict(analysis.model_dump(), recent_dialog=history[-3:])
        calls = iter(turn["calls"])
        result = ask(question, session["review"], context, llm=lambda _: next(calls))
        if result["events"] != turn["events"] or result["answer"] != turn["answer"]:
            raise ValueError("Результаты инструментов изменились. Нужно обновить запись.")
        show_result(result)
        if any(e["tool"] == "search_reviews" for e in result["events"]):
            print("  В истории у смешанного отзыва одна метка, заданная при заполнении БД.")
        history.append(dict(question=question, answer=result["answer"]))

    case = next(c for c in read("data/rag_cases.json") if c["id"] == 19)
    rag = read("results_hw5.json")
    row = next(r for r in rag["runs"] if r["id"] == case["id"] and r["mode"] == "combined")
    record = rag["answers"][row["response"]]
    print("\nОтдельная проверка регламента из ДЗ 5")
    print("/rules", case["question"])
    check_rules(case["question"], llm=lambda _: record["generation"], expected_ids=row["ids"])


def check_rules(question, llm=generate, expected_ids=None):
    items = get_index().search(question, "combined")
    ids = [c.id for c in items]
    if expected_ids is not None and ids != expected_ids:
        raise ValueError("Для новой выдачи нужна новая запись ответа.")
    print("  Найденные разделы —", ", ".join(ids) or "нет совпадений")
    result = answer(question, items, llm)
    print(result["answer"])
    for claim in result["claims"]:
        print(f"  {claim['source']} · «{claim['quote']}»")
    return result["answer"]


def live():
    from src.workflow import analyze_workflow

    review = input("Отзыв покупателя > ").strip()
    if not review:
        return
    analysis, tokens, report = analyze_workflow(review, mode="a")
    if report.final_status != "ok":
        print("Не удалось извлечь аспекты. Нужна ручная проверка.")
        return
    show_review(review, analysis)
    print(f"\nАнализ · {tokens} токенов. Пустая строка завершает диалог.")
    print("/rules вопрос — проверить регламент напрямую. /ticket medium — создать тикет.")
    history = []
    ticket_created = False
    while question := input("\nВопрос > ").strip():
        if question == "/rules" or question.startswith("/rules "):
            query = question[6:].strip()
            if not query:
                print("Введите полный вопрос после /rules.")
                continue
            try:
                reply = check_rules(query)
            except Exception as exc:
                print("Не удалось проверить регламент.", type(exc).__name__)
                continue
            history.append(dict(question=query, answer=reply))
            continue
        write = question == "/ticket" or question.startswith("/ticket ")
        if write:
            if ticket_created:
                print("Тикет для этого отзыва уже создан.")
                continue
            question = "Создай тикет по текущему отзыву. " + question[7:].strip()
        context = dict(analysis.model_dump(), recent_dialog=history[-3:])
        result = ask(question, review, context, allow_ticket=write)
        show_result(result)
        for event in result["events"]:
            if event["tool"] == "create_support_ticket" and "ticket_id" in event["result"]:
                ticket_created = True
                if event["id"] not in result["use"]:
                    print("Тикет сохранён под номером", event["result"]["ticket_id"])
        print(f"Модель · {result['llm_calls']} выз. · {result['tokens']} токенов · {result['latency_s']:.2f} с")
        history.append(dict(question=question, answer=result["answer"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review Analyzer")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="показать пример без ключа")
    mode.add_argument("--live", action="store_true", help="разобрать отзыв через DeepSeek")
    args = parser.parse_args()
    if args.live:
        try:
            live()
        except (KeyboardInterrupt, EOFError):
            print()
        except (RuntimeError, ValueError):
            print("Не удалось разобрать отзыв. Проверьте подключение к DeepSeek и настройки .env.")
            raise SystemExit(1)
    else:
        demo()
