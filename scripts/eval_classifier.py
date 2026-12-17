"""Evaluate the document event classifier (GroupKFold by deal) against a majority baseline.

  python scripts/eval_classifier.py
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.classifier import evaluate, top_features, train_and_save  # noqa: E402

if __name__ == "__main__":
    r = evaluate()
    print(f"accuracy {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}")
    print(f"majority baseline accuracy {r['baseline_majority_accuracy']:.3f}  macro-F1 {r['baseline_majority_macro_f1']:.3f}")
    print(r["report"])
    feats = top_features(train_and_save())
    for c, f in feats.items():
        print(f"{c:20s} {f}")
    r["top_features"] = feats
    config.RESULTS_DIR.mkdir(exist_ok=True)
    json.dump({k: (float(v) if isinstance(v, float) else v) for k, v in r.items()},
              open(config.RESULTS_DIR / "classifier_eval.json", "w"), indent=1)
