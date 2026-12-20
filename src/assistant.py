import argparse

from pydantic import Field

from src.agent import run
from src.generation import generate
from src.rag import answer, get_index
from src.tool_calling import TOOL_REGISTRY
from src.tools.review_tools import ToolArgs


class KnowledgeArgs(ToolArgs):
    question: str = Field(min_length=3, max_length=600, description=(
        "Вопрос о правиле из регламентов поддержки. Сохрани условия и точные коды из вопроса."
    ))


def ask(question, review="", analysis=None, *, allow_ticket=False, llm=generate):
    tools = TOOL_REGISTRY.copy()
    generations = []

    def search_knowledge(args):
        items = get_index().search(args.question, "combined")
        response = answer(args.question, items, llm)
        generations.append(response.pop("generation"))
        return dict(ids=[c.id for c in items], **response)

    tools["search_knowledge"] = KnowledgeArgs, search_knowledge
    result = run(question, review, analysis, tools=tools, allow_ticket=allow_ticket, llm=llm)
    result["rag_calls"] = generations
    result["llm_calls"] += len(generations)
    for call in generations:
        if result["tokens"] is None or call["tokens"] is None:
            result["tokens"] = None
        else:
            result["tokens"] += call["tokens"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--review", default="")
    parser.add_argument("--allow-ticket", action="store_true")
    args = parser.parse_args()
    analysis = None
    if args.review:
        from src.workflow import analyze_workflow

        parsed, _, report = analyze_workflow(args.review, mode="a")
        if report.final_status != "ok":
            print("Нужна ручная проверка отзыва.")
            return
        analysis = parsed.model_dump()
        print(parsed.model_dump_json(indent=2))
    result = ask(args.question, args.review, analysis, allow_ticket=args.allow_ticket)
    for event in result["events"]:
        print(event["step"], event["tool"], event["args"], event["result"].get("error", "ok"))
    print(result["answer"])


if __name__ == "__main__":
    main()
