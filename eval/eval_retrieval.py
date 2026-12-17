"""Оценка поиска по лору: Hit@1, Recall@3, Recall@5 и MRR для каждого режима.

Запуск из корня проекта:
    python -m eval.eval_retrieval            # режимы без API
    python -m eval.eval_retrieval --dense    # плюс эмбеддинги OpenAI
"""
import argparse
import json
from pathlib import Path

from rag import default_index

QUERIES = Path(__file__).parent / "retrieval_queries.json"
RESULTS = Path(__file__).parent / "results"


def evaluate(index, mode, queries):
    hit1 = recall3 = recall5 = mrr = 0.0
    misses = []
    for item in queries:
        ranked = [index.documents[i].metadata["id"] for i in index.rank(item["query"], mode)]
        relevant = set(item["relevant"])
        hit1 += ranked[0] in relevant
        recall3 += len(relevant & set(ranked[:3])) / len(relevant)
        recall5 += len(relevant & set(ranked[:5])) / len(relevant)
        first = next((rank for rank, doc in enumerate(ranked, 1) if doc in relevant), None)
        mrr += 1 / first if first else 0
        if ranked[0] not in relevant:
            misses.append({"query": item["query"], "expected": item["relevant"], "top3": ranked[:3]})
    n = len(queries)
    return {
        "mode": mode, "Hit@1": hit1 / n, "Recall@3": recall3 / n,
        "Recall@5": recall5 / n, "MRR": mrr / n, "misses": misses,
    }


def main(with_dense=False):
    queries = json.loads(QUERIES.read_text(encoding="utf-8"))
    index = default_index(with_dense)
    modes = ["bm25", "bm25_stem", "tfidf", "hybrid"]
    if with_dense:
        modes += ["dense", "hybrid_dense"]
    rows = [evaluate(index, mode, queries) for mode in modes]
    print(f"Запросов: {len(queries)}, фрагментов: {len(index.documents)}\n")
    print(f"{'режим':<14}{'Hit@1':>8}{'R@3':>8}{'R@5':>8}{'MRR':>8}")
    for row in rows:
        print(f"{row['mode']:<14}{row['Hit@1']:>8.3f}{row['Recall@3']:>8.3f}"
              f"{row['Recall@5']:>8.3f}{row['MRR']:>8.3f}")
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "retrieval.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nПодробности и промахи сохранены в {path.as_posix()}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", action="store_true", help="добавить эмбеддинги OpenAI")
    main(parser.parse_args().dense)
