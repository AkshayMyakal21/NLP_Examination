"""Evaluate the verifier on a claims file (lexical only vs NLI on all sentences vs full verifier).

  python scripts/eval_verifier.py
  python scripts/eval_verifier.py --claims eval/claims_test.csv --tag test
"""
import argparse, csv, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: E402
from src.kb import KnowledgeBase  # noqa: E402
from src.verifier import check_support, verify_claim, verify_claim_with_retrieval  # noqa: E402

LABELS = ["SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", default=str(ROOT / "eval" / "claims.csv")); ap.add_argument("--tag", default="dev")
    ap.add_argument("--nli", help="NLI cross-encoder to use (resource experiment), default config.NLI_MODEL")
    a = ap.parse_args()
    if a.nli:
        config.NLI_MODEL = a.nli
    kb = KnowledgeBase.load()
    claims = list(csv.DictReader(open(a.claims, encoding="utf-8")))
    gold = [c["label"] for c in claims]
    preds = {"lexical_only": [], "nli_all_sentences": [], "full_verifier": []}
    rows, t0 = [], time.time()
    cache = {}
    for c in claims:
        hits = kb.hits(kb.search(c["claim"], "hybrid", k=config.TOP_K))
        cache[c["claim_id"]] = hits
        lex, _ = check_support(c["claim"], " ".join(h["text"] for h in hits))
        preds["lexical_only"].append("SUPPORTED" if lex == "SUPPORTED" else "NOT_ENOUGH_INFO")
        preds["nli_all_sentences"].append(verify_claim(c["claim"], hits, lexical_guard=False, select=False)["label"])
        full = verify_claim_with_retrieval(kb, c["claim"])
        preds["full_verifier"].append(full["label"])
        rows.append({"claim_id": c["claim_id"], "claim": c["claim"], "gold": c["label"], "pred": full["label"],
                     "entailment": full["entailment"], "contradiction": full["contradiction"],
                     "evidence": full["evidence"], "reasons": full["reasons"], "rounds": full["rounds"]})
        mark = "" if full["label"] == c["label"] else "  <-- error"
        print(f"{c['claim_id']} gold={c['label']:15s} pred={full['label']:15s} e={full['entailment']:.2f} "
              f"c={full['contradiction']:.2f}{mark}")
    secs = time.time() - t0
    report = {"n": len(claims), "seconds_total": round(secs, 1), "methods": {}}
    for m, p in preds.items():
        report["methods"][m] = {"accuracy": round(accuracy_score(gold, p), 3),
                                "macro_f1": round(f1_score(gold, p, labels=LABELS, average="macro", zero_division=0), 3)}
        print(f"\n== {m}: acc={report['methods'][m]['accuracy']:.3f} macroF1={report['methods'][m]['macro_f1']:.3f}")
    print(classification_report(gold, preds["full_verifier"], labels=LABELS, zero_division=0))
    print("confusion (rows=gold, cols=pred):", LABELS)
    print(confusion_matrix(gold, preds["full_verifier"], labels=LABELS))
    # threshold sweep (NLI-only verdicts recomputed on the cached evidence)
    sweep = []
    for thr in (0.3, 0.5, 0.7, 0.9):
        p = [verify_claim(c["claim"], cache[c["claim_id"]], support_thr=thr, contra_thr=thr)["label"] for c in claims]
        sweep.append({"threshold": thr, "accuracy": round(accuracy_score(gold, p), 3),
                      "macro_f1": round(f1_score(gold, p, labels=LABELS, average="macro", zero_division=0), 3)})
        print(f"threshold {thr}: acc={sweep[-1]['accuracy']:.3f} macroF1={sweep[-1]['macro_f1']:.3f}")
    report["threshold_sweep"] = sweep
    report["claims"] = rows
    json.dump(report, open(config.RESULTS_DIR / f"verifier_eval_{a.tag}.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
