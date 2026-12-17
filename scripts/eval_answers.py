"""End-to-end answer evaluation with a closed-book baseline.

  python scripts/eval_answers.py
  python scripts/eval_answers.py --limit 14 --model Qwen/Qwen2.5-0.5B-Instruct --tag qwen05 --no-closed-book
  python scripts/eval_answers.py --limit 14 --context 300 --tag ctx300 --no-closed-book
"""
import argparse, csv, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.answer_metrics import abstained, key_fact_recall, semantic_sim  # noqa: E402
from src.generate import closed_book_answer  # noqa: E402
from src.investigate import investigate  # noqa: E402
from src.kb import KnowledgeBase  # noqa: E402


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int); ap.add_argument("--model"); ap.add_argument("--context", type=int)
    ap.add_argument("--tag", default="main"); ap.add_argument("--no-closed-book", action="store_true")
    ap.add_argument("--no-multistep", action="store_true"); ap.add_argument("--strategy", default=config.DEFAULT_STRATEGY)
    a = ap.parse_args()
    kb = KnowledgeBase.load()
    qs = [r for r in csv.DictReader(open(ROOT / "eval" / "queries.csv", encoding="utf-8")) if r["needs_holdout"] == "False"]
    if a.limit:   # stratified subset: the first n/7 queries of every type
        per = max(1, a.limit // 7)
        qs = [q for t in config.INTENT_LABELS for q in [x for x in qs if x["query_type"] == t][:per]]
    rows = []
    for i, q in enumerate(qs, 1):
        t0 = time.time()
        rep = investigate(kb, q["query"], strategy=a.strategy, use_multistep=not a.no_multistep, llm_model=a.model,
                          max_context_words=a.context)
        total = time.time() - t0
        gold = set(q["relevant_docs"].split(";")) if q["relevant_docs"] else set()
        cites = rep["citations"]
        row = {"qid": q["qid"], "type": q["query_type"], "query": q["query"], "reference": q["reference_answer"],
               "answer": rep["answer"], "abstained": abstained(rep["answer"]),
               "kfr": None if q["query_type"] == "unanswerable" else key_fact_recall(rep["answer"], q["reference_answer"]),
               "citation_precision": (sum(c in gold for c in cites) / len(cites)) if cites and gold else None,
               "verdict": rep["verification"]["verdict"], "confidence": rep["verification"]["confidence"],
               "uncertainty": rep["uncertainty"]["level"], "intent": rep["intent"], "rounds": len(rep["rounds"]),
               "genuine_conflicts": len(rep["genuine_conflicts"]), "explained_differences": len(rep["explained_differences"]),
               "prompt_tokens": rep["prompt_tokens"], "timings": rep["timings"], "total_s": round(total, 1)}
        if not a.no_closed_book:
            cb = closed_book_answer(q["query"], a.model)
            row.update({"closed_book": cb["answer"], "closed_book_abstained": abstained(cb["answer"]),
                        "closed_book_kfr": None if q["query_type"] == "unanswerable" else key_fact_recall(cb["answer"], q["reference_answer"])})
        rows.append(row)
        print(f"[{i}/{len(qs)}] {q['qid']} {q['query_type']:13s} kfr={row['kfr']} cb_kfr={row.get('closed_book_kfr')} "
              f"verdict={row['verdict']} abst={row['abstained']} {total:.0f}s", flush=True)

    sims = semantic_sim([r["answer"] for r in rows], [r["reference"] for r in rows])
    for r, s in zip(rows, sims):
        r["semantic_sim"] = round(s, 3)
    if not a.no_closed_book:
        for r, s in zip(rows, semantic_sim([r["closed_book"] for r in rows], [r["reference"] for r in rows])):
            r["closed_book_semantic_sim"] = round(s, 3)

    ans = [r for r in rows if r["type"] != "unanswerable"]
    una = [r for r in rows if r["type"] == "unanswerable"]
    summ = {"tag": a.tag, "model": a.model or config.LLM_MODEL, "context_words": a.context or config.MAX_CONTEXT_WORDS,
            "n": len(rows),
            "system": {"key_fact_recall": mean([r["kfr"] for r in ans]), "semantic_sim": mean([r["semantic_sim"] for r in ans]),
                       "abstain_on_unanswerable": mean([float(r["abstained"]) for r in una]),
                       "false_abstain_on_answerable": mean([float(r["abstained"]) for r in ans]),
                       "citation_precision": mean([r["citation_precision"] for r in ans]),
                       "avg_prompt_tokens": mean([r["prompt_tokens"] for r in rows]),
                       "avg_total_s": mean([r["total_s"] for r in rows]),
                       "avg_generation_s": mean([r["timings"].get("generation_s") for r in rows]),
                       "avg_retrieval_s": mean([r["timings"].get("retrieval_s") for r in rows]),
                       "avg_verification_s": mean([r["timings"].get("verification_s") for r in rows])},
            "by_type": {t: {"kfr": mean([r["kfr"] for r in rows if r["type"] == t]),
                            "abstained": mean([float(r["abstained"]) for r in rows if r["type"] == t])}
                        for t in config.INTENT_LABELS}}
    if not a.no_closed_book:
        summ["closed_book"] = {"key_fact_recall": mean([r["closed_book_kfr"] for r in ans]),
                               "semantic_sim": mean([r["closed_book_semantic_sim"] for r in ans]),
                               "abstain_on_unanswerable": mean([float(r["closed_book_abstained"]) for r in una]),
                               "false_abstain_on_answerable": mean([float(r["closed_book_abstained"]) for r in ans])}
    # does the verifier verdict track answer quality?
    summ["verifier_vs_quality"] = {v: {"n": len(g), "mean_kfr": mean([r["kfr"] for r in g])}
                                   for v in ("SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "ABSTAINED")
                                   for g in [[r for r in ans if r["verdict"] == v]] if g}
    print(json.dumps(summ, indent=1))
    out = config.RESULTS_DIR / f"answers_{a.tag}.json"
    json.dump({"summary": summ, "rows": rows}, open(out, "w"), indent=1, default=str)
    print("saved", out)


if __name__ == "__main__":
    main()
