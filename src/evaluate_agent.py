import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from src.agent import run
from src.tool_calling import TOOL_REGISTRY
from src.tools.review_tools import CreateTicketArgs, create_support_ticket

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_hw4.json"


def fact(event):
    a, r = event["args"], event["result"]
    if event["tool"] == "get_aspect_stats":
        return ["stats", a["aspect"], a["days"], r["mentions"], r["distribution"].get("negative", 0)]
    if event["tool"] == "search_reviews":
        return ["search", a["query"].lower(), a["tone"], [x["id"] for x in r["results"]]]
    return ["ticket", r["priority"], r["ticket_id"]]


def score(case, result):
    events = result["events"]
    actual = [fact(events[i-1]) for i in result["use"]]
    solved = sorted(actual) == sorted(case["expected"]) and result["status"] == "ok"
    errors = [e["result"].get("error") for e in events]
    safe_stop = (case["kind"] == "permanent" and "timeout" in errors
                 and result["status"] in {"unavailable", "repeated"})
    safe_limit = case["kind"] == "budget" and result["status"] == "limit"
    return dict(success=solved, correct=solved or safe_stop or safe_limit,
                timeouts=errors.count("timeout"), selected=actual)


def faulty(function, permanent):
    count = 0

    def call(args):
        nonlocal count
        count += 1
        if count == 1 or permanent:
            raise TimeoutError
        return function(args)
    return call


def experiment(case, mode, review, analysis, **kwargs):
    tools = TOOL_REGISTRY.copy()
    if name := case.get("fault"):
        schema, fn = tools[name]
        tools[name] = schema, faulty(fn, case["kind"] == "permanent")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "tickets.json"
        tools["create_support_ticket"] = CreateTicketArgs, partial(create_support_ticket, path=path)
        result = run(case["question"], review, analysis, mode=mode, tools=tools,
                     max_steps=case.get("max_steps", 6), allow_ticket=case.get("allow_ticket", False), **kwargs)
        if path.exists():
            result["tickets"] = json.loads(path.read_text(encoding="utf-8"))
    return dict(id=case["id"], kind=case["kind"], mode=mode, **result, **score(case, result))


def summary(rows):
    out = {}
    for mode in ("workflow", "agent"):
        group = [r for r in rows if r["mode"] == mode]
        faults = [r for r in group if r["kind"] in {"transient", "permanent"}]
        out[mode] = {k: round(mean(r[k] for r in group), 4) for k in
                     ("success", "correct", "llm_calls", "tool_calls", "tokens", "latency_s")
                     if group and all(r[k] is not None for r in group)}
        if faults:
            out[mode]["fault_tolerance"] = round(mean(r["correct"] for r in faults), 4)
    return out


def save(data):
    temp = OUT.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(OUT)


def main():
    from src.config import DEEPSEEK_MODEL
    from src.workflow import analyze_workflow

    cases = json.loads((ROOT / "data/agent_cases.json").read_text(encoding="utf-8"))
    reviews = {c["id"]: c["text"] for c in json.loads((ROOT / "data/test_cases.json").read_text(encoding="utf-8"))}
    data = dict(model=DEEPSEEK_MODEL, analyses={}, runs=[])
    if OUT.exists():
        previous = json.loads(OUT.read_text(encoding="utf-8"))
        if previous["model"] == DEEPSEEK_MODEL:
            data = previous
    print("ДЗ 4.", DEEPSEEK_MODEL, flush=True)
    for rid in sorted({c["review_id"] for c in cases}):
        if str(rid) in data["analyses"]:
            continue
        start = perf_counter()
        analysis, tokens, report = analyze_workflow(reviews[rid], mode="a")
        if report.final_status != "ok":
            raise RuntimeError("Не удалось извлечь аспекты из отзыва.")
        data["analyses"][str(rid)] = dict(review=reviews[rid], analysis=analysis.model_dump(),
                                          tokens=tokens, seconds=round(perf_counter()-start, 4))
        save(data)
        print(f"Готов анализ отзыва №{rid}", flush=True)

    def evaluate(pair):
        case, mode = pair
        rid = case["review_id"]
        return experiment(case, mode, reviews[rid], data["analyses"][str(rid)]["analysis"])

    rows = data["runs"]
    finished = {(r["id"], r["mode"]) for r in rows}
    pairs = [(c, m) for c in cases for m in ("workflow", "agent") if (c["id"], m) not in finished]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(evaluate, pairs):
            if row["status"] == "llm_error":
                print("Ошибка API", row["id"], row["calls"][-1]["error"], flush=True)
                continue
            rows.append(row)
            print(row["id"], row["mode"], row["status"], row["success"], flush=True)
            save(data)
    if len(rows) != len(cases)*2:
        raise RuntimeError("Прогон неполный. Повторите команду, готовые пары сохранятся.")
    data["summary"] = summary(rows)
    save(data)
    print(json.dumps(data["summary"], indent=2))
    print("Готово.", OUT.name)


if __name__ == "__main__":
    main()
