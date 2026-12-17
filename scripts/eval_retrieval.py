"""Retrieval evaluation per strategy (Recall@k, Hit@k, MRR, latency, router accuracy).

  python scripts/eval_retrieval.py
  python scripts/eval_retrieval.py --strategies bm25 dense --k 5 --no-rerank
"""
import argparse, csv, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.kb import KnowledgeBase  # noqa: E402


def load_queries(include_holdout=False):
    rows = list(csv.DictReader(open(config.ROOT / "eval" / "queries.csv", encoding="utf-8")))
    return [r for r in rows if r["relevant_docs"] and (include_holdout or r["needs_holdout"] == "False")]


def doc_ranking(kb, ranked):
    seen, docs = set(), []
    for cid, _ in ranked:
        d = kb.chunks[cid]["doc_id"]
        if d not in seen:
            seen.add(d); docs.append(d)
    return docs


def evaluate(kb, strategies, k=5, rerank=None, queries=None, verbose=False):
    queries = queries or load_queries()
    results = {}
    for strat in strategies:
        rec, hit, mrr, lat, rows = [], [], [], [], []
        for q in queries:
            gold = set(q["relevant_docs"].split(";"))
            t0 = time.time()
            ranked, trace = kb.search(q["query"], strategy=strat, k=max(k, 10), rerank=rerank, return_trace=True)
            lat.append(time.time() - t0)
            docs = doc_ranking(kb, ranked)
            top = docs[:k]
            r = len(gold & set(top)) / len(gold)
            first = next((i for i, d in enumerate(docs[:10], 1) if d in gold), None)
            rec.append(r); hit.append(1.0 if gold & set(top) else 0.0); mrr.append(1 / first if first else 0.0)
            rows.append({"qid": q["qid"], "type": q["query_type"], "recall": r, "rr": mrr[-1],
                         "intent": trace.get("intent", "")})
        n = len(queries)
        by_type = {}
        for row in rows:
            by_type.setdefault(row["type"], []).append(row["recall"])
        res = {"recall@k": sum(rec) / n, "hit@k": sum(hit) / n, "mrr": sum(mrr) / n,
               "latency_ms": 1000 * sum(lat) / n,
               "recall_by_type": {t: round(sum(v) / len(v), 3) for t, v in by_type.items()}, "rows": rows}
        if strat.startswith("adaptive"):
            res["router_accuracy"] = sum(r["intent"] == q["query_type"] for r, q in zip(rows, queries)) / n
        results[strat] = res
        if verbose:
            print(f"{strat:14s} R@{k}={res['recall@k']:.3f} Hit@{k}={res['hit@k']:.3f} MRR={res['mrr']:.3f} "
                  f"lat={res['latency_ms']:.0f}ms" + (f" router_acc={res.get('router_accuracy', 0):.2f}" if 'router_accuracy' in res else ""))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["tfidf", "bm25", "dense", "graph", "hybrid", "adaptive", "adaptive_bert"])
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--no-rerank", action="store_true")
    a = ap.parse_args()
    kb = KnowledgeBase.load()
    res = evaluate(kb, a.strategies, a.k, rerank=False if a.no_rerank else None, verbose=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    out = config.RESULTS_DIR / "retrieval_eval.json"
    json.dump({s: {k: v for k, v in r.items() if k != "rows"} for s, r in res.items()}, open(out, "w"), indent=1)
    for s, r in res.items():
        print(s, r["recall_by_type"])
    print("saved", out)
