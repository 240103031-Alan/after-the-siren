"""Эксперимент трека F: одна LLM в трёх конфигурациях на одних и тех же задачах.

Запуск из корня проекта:
    python -m eval.run_experiment                    # только контроль без LLM (rules)
    python -m eval.run_experiment --llm              # rules + no_tools + tools + graph
    python -m eval.run_experiment --llm --only T12,T14 --configs graph

Ключ берётся из переменной окружения OPENAI_API_KEY. Модель — флаг --model
или OPENAI_MODEL (по умолчанию gpt-4.1-mini).

Результаты: eval/results/experiment.json (все прогоны с трассировками)
и eval/results/summary.md (таблицы метрик и примеры ошибок).
"""
import argparse
import copy
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from demo import Room
from eval.configs import CONFIGS, LLM_CONFIGS, LLMCallCounter, make_llm

TASKS = Path(__file__).parent / "tasks.json"
RESULTS = Path(__file__).parent / "results"
DEFAULT_DICE = 12


def normalize(inventory):
    return {player: {k: v for k, v in bag.items() if v} for player, bag in inventory.items()}


def make_room(task):
    room = Room.with_players(*task["players"])
    if "inventory" in task:
        room.inventory = copy.deepcopy(task["inventory"])
    return room


def check(task, turns, room):
    """Вернуть список нарушенных критериев (пустой список — задача решена)."""
    expect, failures = task["expect"], []
    if "inventory" in expect and normalize(room.inventory) != expect["inventory"]:
        failures.append(f"inventory: ожидалось {expect['inventory']}, "
                        f"получено {normalize(room.inventory)}")
    if "events" in expect and len(room.events) != expect["events"]:
        failures.append(f"events: ожидалось {expect['events']}, получено {len(room.events)}")
    for index, rule in expect.get("turn", {}).items():
        turn = turns[int(index)]
        if rule.get("question") and "?" not in turn["response"]:
            failures.append(f"ход {index}: мастер не задал уточняющий вопрос")
        if "inventory" in rule and turn["inventory"] != rule["inventory"]:
            failures.append(f"ход {index}: инвентарь изменился до уточнения {turn['inventory']}")
        words = rule.get("contains_any")
        if words and not any(w.casefold() in turn["response"].casefold() for w in words):
            failures.append(f"ход {index}: в ответе нет ни одного из {words}")
    return failures


def run_task(task, config, llm=None, counter=None):
    room = make_room(task)
    dice_value = task.get("dice", DEFAULT_DICE)
    runner = CONFIGS[config](room, lambda: dice_value, task.get("fail_next", False), llm)
    calls_before = counter.calls if counter else 0
    started = time.perf_counter()
    turns = []
    for text in task["turns"]:
        try:
            response = runner.play(text)
        except Exception as error:  # конфигурация не должна ронять весь эксперимент
            response = f"[исключение {type(error).__name__}: {error}]"
        turns.append({"text": text, "response": str(response),
                      "inventory": normalize(room.inventory)})
    failures = check(task, turns, room)
    trace = runner.trace
    tool_calls = sum(1 for entry in trace if entry["tool"] not in {"interpret_action", "llm_reply"})
    llm_calls = (counter.calls - calls_before) if counter else 0
    return {
        "task": task["id"], "category": task["category"], "config": config,
        "success": not failures, "failures": failures, "turns": turns,
        "events": len(room.events),
        "tool_calls": tool_calls, "llm_calls": llm_calls, "steps": tool_calls + llm_calls,
        "seconds": round(time.perf_counter() - started, 2),
        "trace": json.loads(json.dumps(trace, ensure_ascii=False, default=str)),
    }


def summarize(runs, configs):
    lines = ["# Результаты эксперимента\n", "## Общие метрики\n",
             "| Конфигурация | Решено | Доля | Ср. шагов | Ср. вызовов инструментов "
             "| Ср. вызовов LLM |", "|---|---|---|---|---|---|"]
    by_config = defaultdict(list)
    for run in runs:
        by_config[run["config"]].append(run)
    for config in configs:
        group = by_config[config]
        n = len(group)
        solved = sum(r["success"] for r in group)
        lines.append(
            f"| {config} | {solved}/{n} | {solved / n:.0%} | "
            f"{sum(r['steps'] for r in group) / n:.2f} | "
            f"{sum(r['tool_calls'] for r in group) / n:.2f} | "
            f"{sum(r['llm_calls'] for r in group) / n:.2f} |")

    categories = sorted({r["category"] for r in runs})
    lines += ["\n## Доля решённых задач по категориям\n",
              "| Категория | " + " | ".join(configs) + " |",
              "|---|" + "---|" * len(configs)]
    for category in categories:
        cells = []
        for config in configs:
            group = [r for r in by_config[config] if r["category"] == category]
            cells.append(f"{sum(r['success'] for r in group)}/{len(group)}")
        lines.append(f"| {category} | " + " | ".join(cells) + " |")

    lines.append("\n## Проваленные задачи\n")
    for config in configs:
        failed = [r for r in by_config[config] if not r["success"]]
        lines.append(f"### {config}: {len(failed)}\n")
        kinds = Counter(f.split(":")[0] for r in failed for f in r["failures"])
        if kinds:
            lines.append("Типы нарушений: " + ", ".join(f"{k} — {v}" for k, v in kinds.items()) + "\n")
        for run in failed:
            lines.append(f"- **{run['task']}** ({run['category']}): " + "; ".join(run["failures"]))
            for turn in run["turns"]:
                lines.append(f"  - «{turn['text']}» → {turn['response'][:160]}")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="запустить LLM-конфигурации")
    parser.add_argument("--configs", help="список конфигураций через запятую")
    parser.add_argument("--only", help="идентификаторы задач через запятую")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--price-in", type=float, default=0.40,
                        help="цена за 1M входных токенов, $ (проверьте на сайте OpenAI)")
    parser.add_argument("--price-out", type=float, default=1.60,
                        help="цена за 1M выходных токенов, $")
    parser.add_argument("--max-cost", type=float, default=1.0,
                        help="остановить прогон, если оценка стоимости превысит, $")
    args = parser.parse_args()

    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    configs = ["rules", *LLM_CONFIGS] if args.llm else ["rules"]
    if args.configs:
        configs = args.configs.split(",")

    llm = counter = None
    if any(c in LLM_CONFIGS for c in configs):
        if not os.getenv("OPENAI_API_KEY"):
            parser.error("Для LLM-конфигураций задайте переменную окружения OPENAI_API_KEY")
        counter = LLMCallCounter()
        llm = make_llm(args.model, counter)

    runs = []
    stopped = False
    for config in configs:
        for task in tasks:
            tokens_before = (counter.input_tokens, counter.output_tokens) if counter else (0, 0)
            run = run_task(task, config, llm, counter)
            if counter:
                run["input_tokens"] = counter.input_tokens - tokens_before[0]
                run["output_tokens"] = counter.output_tokens - tokens_before[1]
            runs.append(run)
            mark = "✓" if run["success"] else "✗"
            spent = f" [${counter.cost(args.price_in, args.price_out):.3f}]" if counter else ""
            print(f"{config:<9} {task['id']} {mark}{spent} {'; '.join(run['failures'])[:100]}")
            if counter and counter.cost(args.price_in, args.price_out) > args.max_cost:
                print(f"\nОстановлено: оценка стоимости превысила ${args.max_cost}.")
                stopped = True
                break
        if stopped:
            break
    configs = [c for c in configs if any(r["config"] == c for r in runs)]

    RESULTS.mkdir(exist_ok=True)
    meta = {"model": args.model if llm else None, "configs": configs, "tasks": len(tasks),
            "stopped_by_budget": stopped}
    if counter:
        meta |= {"llm_calls": counter.calls, "input_tokens": counter.input_tokens,
                 "output_tokens": counter.output_tokens,
                 "estimated_cost_usd": round(counter.cost(args.price_in, args.price_out), 4)}
        print(f"\nТокены: вход {counter.input_tokens}, выход {counter.output_tokens}, "
              f"оценка стоимости ${meta['estimated_cost_usd']}")
    (RESULTS / "experiment.json").write_text(
        json.dumps({"meta": meta, "runs": runs}, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = summarize(runs, configs)
    (RESULTS / "summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary.split("\n## Проваленные")[0])
    print(f"Полные результаты: {(RESULTS / 'experiment.json').as_posix()}")


if __name__ == "__main__":
    main()
