"""Compare single-step, bigger top-k and iterative retrieval; --answers adds the hop-removal test.

  python scripts/eval_multihop.py
  python scripts/eval_multihop.py --answers
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from scripts.eval_retrieval import load_queries  # noqa: E402
from src.answer_metrics import key_fact_recall  # noqa: E402
from src.kb import KnowledgeBase  # noqa: E402
from src.multihop import iterative_search  # noqa: E402


def doc_recall(hits, gold):
    return len(gold & {h["doc_id"] for h in hits}) / len(gold)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--answers", action="store_true")
    ap.add_argument("--types", nargs="+", default=["multi_hop", "contradiction"])
    a = ap.parse_args()
    kb = KnowledgeBase.load()
    qs = [q for q in load_queries() if q["query_type"] in a.types]
    rows = []
    for q in qs:
        gold = set(q["relevant_docs"].split(";"))
        single = kb.hits(kb.search(q["query"], config.DEFAULT_STRATEGY, k=config.TOP_K))
        single = [h for h in single][: max(config.TOP_K, len(single))]
        it, rounds = iterative_search(kb, q["query"])
        # same passage budget as the iterative result
        bigk = kb.hits(kb.search(q["query"], config.DEFAULT_STRATEGY, k=len(it)))[: len(it)]
        row = {"qid": q["qid"], "type": q["query_type"], "n_iterative": len(it), "n_rounds": len(rounds),
               "single": doc_recall(single, gold), "bigger_k": doc_recall(bigk, gold), "iterative": doc_recall(it, gold),
               "rounds": rounds}
        # evidence-level test: key facts with all rounds vs the first round only
        hop1 = [h for h in it if h["round"] == 1]
        row["evidence_kfr_all_hops"] = key_fact_recall(" ".join(h["text"] for h in it), q["reference_answer"])
        row["evidence_kfr_hop1_only"] = key_fact_recall(" ".join(h["text"] for h in hop1), q["reference_answer"])
        row["evidence_kfr_single"] = key_fact_recall(" ".join(h["text"] for h in single), q["reference_answer"])
        print(f"{q['qid']} single={row['single']:.2f} bigger_k({len(it)})={row['bigger_k']:.2f} "
              f"iterative={row['iterative']:.2f} rounds={len(rounds)}  gaps={[r.get('gaps_addressed') for r in rounds[1:]]}")
        if a.answers and len(rounds) > 1:
            from src.generate import generate_answer
            full = generate_answer(q["query"], it)
            hop1 = [h for h in it if h["round"] == 1]
            removed = generate_answer(q["query"], hop1)
            row.update({"answer_full": full["answer"], "answer_hop_removed": removed["answer"],
                        "kfr_full": key_fact_recall(full["answer"], q["reference_answer"]),
                        "kfr_hop_removed": key_fact_recall(removed["answer"], q["reference_answer"])})
            print(f"     key-fact recall full={row['kfr_full']:.2f}  later hops removed={row['kfr_hop_removed']:.2f}")
        rows.append(row)
    summary = {}
    for t in a.types + ["all"]:
        sub = [r for r in rows if t == "all" or r["type"] == t]
        if sub:
            summary[t] = {m: round(sum(r[m] for r in sub) / len(sub), 3) for m in ("single", "bigger_k", "iterative")}
            summary[t]["n"] = len(sub)
            summary[t]["avg_passages_iterative"] = round(sum(r["n_iterative"] for r in sub) / len(sub), 1)
    multi = [r for r in rows if r["n_rounds"] > 1]
    if multi:
        summary["evidence_hop_removal"] = {
            "n_queries_with_later_hops": len(multi),
            "evidence_kfr_all_hops": round(sum(r["evidence_kfr_all_hops"] for r in multi) / len(multi), 3),
            "evidence_kfr_hop1_only": round(sum(r["evidence_kfr_hop1_only"] for r in multi) / len(multi), 3),
            "queries_losing_facts": [r["qid"] for r in multi if r["evidence_kfr_hop1_only"] < r["evidence_kfr_all_hops"]]}
    hop = [r for r in rows if "kfr_full" in r and r["kfr_full"] is not None]
    if hop:
        summary["hop_removal"] = {"n": len(hop), "kfr_full": round(sum(r["kfr_full"] for r in hop) / len(hop), 3),
                                  "kfr_hop_removed": round(sum(r["kfr_hop_removed"] for r in hop) / len(hop), 3)}
    print(json.dumps(summary, indent=1))
    out = config.RESULTS_DIR / ("multihop_eval_answers.json" if a.answers else "multihop_eval.json")
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
