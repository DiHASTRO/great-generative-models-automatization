import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from src.rag import MODES, Index, answer, context

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_hw5.json"


def metrics(ids, gold):
    if not gold:
        return {}
    matches = [i for i, code in enumerate(ids, 1) if code in gold]
    return dict(hit=int(bool(matches)), recall=len(matches)/len(gold),
                mrr=1/matches[0] if matches else 0)


def evaluate_answer(result, gold):
    if not gold:
        return dict(refusal=int(result["status"] == "refused"))
    claims = result["claims"]
    cited = {c["source"] for c in claims}
    covered = 0
    for code, patterns in gold.items():
        text = " ".join(c["text"] for c in claims if c["source"] == code).lower()
        if all(re.search(pattern, text) for pattern in patterns):
            covered += 1
    return dict(complete=covered/len(gold), correct=int(covered == len(gold) and cited == set(gold)),
                cited=int(bool(cited) and cited.issubset(gold)))


def summarize(rows):
    table = {}
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        table[mode] = {}
        for key in ("hit", "recall", "mrr", "ms", "chars", "refusal", "complete", "correct", "cited"):
            values = [r[key] for r in subset if key in r]
            if values:
                table[mode][key] = round(mean(values), 4)
    return table


def retrieve(cases, index):
    rows = []
    for case in cases:
        for mode in MODES:
            q = case["question"]
            items = index.search(q, mode)
            times = []
            for _ in range(31):
                start = perf_counter_ns()
                index.search(q, mode)
                times.append((perf_counter_ns() - start) / 1e6)
            ids = [c.id for c in items]
            rows.append(dict(id=case["id"], mode=mode, type=case["type"], ids=ids,
                             chars=len(context(items)), ms=round(median(times), 6),
                             **metrics(ids, case["gold"])))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-only", action="store_true")
    args = parser.parse_args()
    cases = json.loads((ROOT / "data/rag_cases.json").read_text(encoding="utf-8"))
    index = Index()
    rows = retrieve(cases, index)
    print(json.dumps(summarize(rows), indent=2))
    if args.search_only:
        for c in cases:
            print(c["id"], list(c["gold"]), *[r["ids"] for r in rows if r["id"] == c["id"]])
        return
    from src.config import DEEPSEEK_MODEL

    by_id = {c["id"]: c for c in cases}
    docs = {c.id: c for c in index.items}
    data = dict(model=DEEPSEEK_MODEL, answers={}, runs=rows)
    if OUT.exists():
        previous = json.loads(OUT.read_text(encoding="utf-8"))
        if previous["model"] == DEEPSEEK_MODEL:
            data["answers"] = previous["answers"]
    tasks = {}
    for row in rows:
        key = str(row["id"]) + ":" + ",".join(row["ids"])
        row["response"] = key
        if key not in data["answers"]:
            tasks[key] = (by_id[row["id"]]["question"], [docs[i] for i in row["ids"]])

    def save():
        temp = OUT.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(OUT)

    def evaluate(key):
        try:
            return key, answer(*tasks[key])
        except Exception as exc:
            print(key, type(exc).__name__, flush=True)
            return key, None

    print("ДЗ 5.", DEEPSEEK_MODEL, "Новых запросов:", len(tasks), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for key, result in pool.map(evaluate, tasks):
            if result is not None:
                data["answers"][key] = result
                print(key, result["status"], flush=True)
                save()
    for row in rows:
        if row["response"] not in data["answers"]:
            raise RuntimeError("Не все ответы получены. Повторите запуск.")
        row.update(evaluate_answer(data["answers"][row["response"]], by_id[row["id"]]["gold"]))
    data["summary"] = summarize(rows)
    save()
    print(json.dumps(data["summary"], indent=2))
    print("Готово.", OUT.name)


if __name__ == "__main__":
    main()
