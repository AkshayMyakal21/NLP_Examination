"""Evaluate near-duplicate detection (MinHash Jaccard vs containment, with and without the entity guard).

  python scripts/eval_dedup.py
"""
import csv, itertools, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.dedup import MinHasher, shingles  # noqa: E402
from src.extract import companies_in  # noqa: E402
from src.loaders import load_document  # noqa: E402

MANUAL_GOLD = [("D02_CMA_PDF_Summary_of_provisional", "D02_CMA_PDF_Summary_of_final"),
               ("D01_CMA_PDF_Commencement_notice", "D01_CMA_PDF_Notification_of_commencement")]


def norm_title(t):
    return re.sub(r"[^a-z]", "", t.lower().replace("mergers:", ""))


def main():
    rows = [r for r in csv.DictReader(open(config.DATA / "documents.csv", encoding="utf-8")) if r["split"] == "corpus"]
    text = {r["doc_id"]: load_document(ROOT / r["path"])["text"] for r in rows}
    mh = MinHasher()
    sig = {d: mh.signature(t) for d, t in text.items()}
    size = {d: max(1, len(shingles(t))) for d, t in text.items()}
    comp = {d: set(companies_in(t[:3000])) for d, t in text.items()}
    meta = {r["doc_id"]: r for r in rows}

    gold = set()
    for a, b in itertools.combinations(rows, 2):
        if a["deal_id"] == b["deal_id"] and a["source"] == b["source"] == "European Commission" \
                and norm_title(a["title"]) == norm_title(b["title"]):
            gold.add(frozenset((a["doc_id"], b["doc_id"])))
    for pa, pb in MANUAL_GOLD:
        a = next(d for d in text if d.startswith(pa)); b = next(d for d in text if d.startswith(pb))
        gold.add(frozenset((a, b)))

    pairs = []
    for a, b in itertools.combinations(text, 2):
        j = mh.jaccard(sig[a], sig[b])
        inter = j / (1 + j) * (size[a] + size[b])
        c = min(1.0, inter / min(size[a], size[b]))
        ca, cb = comp[a], comp[b]
        ent_j = len(ca & cb) / len(ca | cb) if ca | cb else 1.0
        pairs.append((a, b, j, c, ent_j, frozenset((a, b)) in gold))

    results = []
    for measure in ("jaccard", "containment"):
        for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            for guard in (0.0, 0.5):
                tp = fp = fn = 0
                for a, b, j, c, ej, g in pairs:
                    s = j if measure == "jaccard" else c
                    pred = s >= thr and ej >= guard
                    tp += pred and g; fp += pred and not g; fn += (not pred) and g
                p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
                f1 = 2 * p * r / (p + r) if p + r else 0.0
                results.append({"measure": measure, "threshold": thr, "entity_guard": guard,
                                "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3), "tp": tp, "fp": fp, "fn": fn})
    results.sort(key=lambda x: -x["f1"])
    print(f"{len(pairs)} pairs, {len(gold)} gold near-duplicate pairs")
    print(f"{'measure':12s} thr  guard   P     R     F1   tp fp fn")
    for r in results[:12]:
        print(f"{r['measure']:12s} {r['threshold']:.1f}  {r['entity_guard']:.1f}   {r['precision']:.3f} {r['recall']:.3f} "
              f"{r['f1']:.3f} {r['tp']:3d} {r['fp']:2d} {r['fn']:2d}")
    best = results[0]
    # show the errors of the best setting
    s_key = 3 if best["measure"] == "containment" else 2
    errs = [(a, b, round(x[s_key], 2), g) for x in pairs for a, b, g in [(x[0], x[1], x[5])]
            if ((x[s_key] >= best["threshold"] and x[4] >= best["entity_guard"]) != g)]
    print("errors of best setting:", errs[:10])
    config.RESULTS_DIR.mkdir(exist_ok=True)
    json.dump({"n_pairs": len(pairs), "n_gold": len(gold), "results": results, "best_errors": errs},
              open(config.RESULTS_DIR / "dedup_eval.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
