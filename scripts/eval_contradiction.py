"""Evaluate the contradiction checker against an NLI-only baseline on eval/contradiction_pairs.csv.

  python scripts/eval_contradiction.py
"""
import argparse, csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support  # noqa: E402
from src.contradiction import compare, nli_only  # noqa: E402

LABELS = ["genuine", "entity", "period", "scope", "terminology", "consistent"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--nli"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.nli:
        config.NLI_MODEL = a.nli
    meta = {r["doc_id"]: r for r in csv.DictReader(open(config.DATA / "documents.csv", encoding="utf-8"))}
    pairs = list(csv.DictReader(open(ROOT / "eval" / "contradiction_pairs.csv", encoding="utf-8")))

    def side(doc, text):
        m = meta.get(doc, {})
        return {"text": text, "source": m.get("source", ""), "date": m.get("date", "")}

    gold, ours, base, probs, rows = [], [], [], [], []
    for p in pairs:
        a, b = side(p["doc_a"], p["text_a"]), side(p["doc_b"], p["text_b"])
        # a synthetic copy inherits the regulator and date of the document it was made from
        if p["synthetic"] == "True":
            b["source"], b["date"] = a["source"], a["date"]
        r = compare(a, b)
        bl, pc = nli_only(a, b)
        gold.append(p["label"]); ours.append(r["label"]); base.append(bl); probs.append(pc)
        rows.append({"pair": p["pair_id"], "gold": p["label"], "ours": r["label"], "nli_only": bl,
                     "p_contradiction": round(pc, 3), "reasons": r["reasons"]})
        flag = "" if r["label"] == p["label"] else "   <-- error"
        print(f"{p['pair_id']}: gold={p['label']:11s} ours={r['label']:11s} nli={pc:.2f}{flag}\n      {r['reasons'][-1]}")

    def binary(pred, name):
        y = [g == "genuine" for g in gold]; yp = [x == "genuine" for x in pred]
        P, R, F, _ = precision_recall_fscore_support(y, yp, average="binary", zero_division=0)
        return {"method": name, "precision": round(P, 3), "recall": round(R, 3), "f1": round(F, 3)}

    report = {"binary": [binary(base, "nli_only@0.5"), binary(ours, "checker")]}
    sweep = []
    for thr in (0.3, 0.5, 0.7, 0.9, 0.95, 0.99):
        sweep.append({"threshold": thr, **binary(["genuine" if p >= thr else "x" for p in probs], f"nli_only@{thr}")})
    report["nli_threshold_sweep"] = sweep
    report["six_class_accuracy"] = round(sum(g == o for g, o in zip(gold, ours)) / len(gold), 3)
    report["pairs"] = rows
    print("\nGENUINE vs NOT (binary):")
    for r in report["binary"] + sweep:
        print(f"  {r['method']:16s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")
    print(f"\n6-class accuracy of the checker: {report['six_class_accuracy']}")
    print(classification_report(gold, ours, labels=LABELS, zero_division=0))
    print("confusion (rows=gold, cols=pred):", LABELS)
    print(confusion_matrix(gold, ours, labels=LABELS))
    config.RESULTS_DIR.mkdir(exist_ok=True)
    json.dump(report, open(config.RESULTS_DIR / f"contradiction_eval{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
