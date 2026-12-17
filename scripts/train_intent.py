"""Fine-tune the BERT intent router and compare it with the rule router and TF-IDF + Logistic Regression.

  python scripts/train_intent.py
  python scripts/train_intent.py --epochs 5 --lr 3e-5
  python scripts/train_intent.py --freeze 8
"""
import argparse, csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from src.intent_model import train, BertRouter, read_csv  # noqa: E402
from src.router import RuleRouter  # noqa: E402


def test_sets():
    q = list(csv.DictReader(open(ROOT / "eval" / "queries.csv", encoding="utf-8")))
    sets = {"eval_queries": ([r["query"] for r in q], [r["query_type"] for r in q])}
    p = ROOT / "eval" / "router_test_classmate.csv"
    if p.exists():
        X, y = read_csv(p)
        if X:
            sets["classmate"] = (X, y)
    return sets


def scores(y, p):
    return {"accuracy": round(accuracy_score(y, p), 3), "macro_f1": round(f1_score(y, p, average="macro", zero_division=0), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int); ap.add_argument("--lr", type=float)
    ap.add_argument("--batch", type=int); ap.add_argument("--maxlen", type=int)
    ap.add_argument("--freeze", type=int); ap.add_argument("--model")
    a = ap.parse_args()
    info = train(a.epochs, a.lr, a.batch, a.maxlen, a.freeze, a.model)
    print(f"trained in {info['train_seconds']:.0f}s, best val acc {info['best_val_acc']:.3f}")

    Xtr, ytr = read_csv(config.DATA / "intent" / "intent_train.csv")
    tfidf_lr = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                         ("clf", LogisticRegression(max_iter=2000, C=5.0))]).fit(Xtr, ytr)
    bert, rules = BertRouter(), RuleRouter()
    report = {"training": info}
    for name, (X, y) in test_sets().items():
        preds = {"rules": [rules.predict(x) for x in X], "tfidf_lr": list(tfidf_lr.predict(X)),
                 "bert": [bert.predict(x) for x in X]}
        report[name] = {m: scores(y, p) for m, p in preds.items()}
        print(f"\n== test set: {name} (n={len(X)})")
        for m, p in preds.items():
            print(f"  {m:9s} acc={report[name][m]['accuracy']:.3f} macroF1={report[name][m]['macro_f1']:.3f}")
        print("\nBERT per class:\n", classification_report(y, preds["bert"], zero_division=0))
        print("confusion (rows=true, cols=pred):", config.INTENT_LABELS)
        print(confusion_matrix(y, preds["bert"], labels=config.INTENT_LABELS))
        report[name]["bert_errors"] = [(x, t, p) for x, t, p in zip(X, y, preds["bert"]) if t != p]
    config.RESULTS_DIR.mkdir(exist_ok=True)
    json.dump(report, open(config.RESULTS_DIR / "intent_eval.json", "w"), indent=1)
    print("saved results/intent_eval.json")


if __name__ == "__main__":
    main()
