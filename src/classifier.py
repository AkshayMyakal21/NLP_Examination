"""Document event classifier: TF-IDF + Logistic Regression."""
import csv

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier

import config
from src.loaders import load_document


def make_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=20000)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=5.0)),
    ])


def doc_text_for_classification(text: str, words=400):
    """Use the beginning of the document: titles and lead paragraphs state the decision."""
    return " ".join(text.split()[:words])


def load_labelled():
    rows = [r for r in csv.DictReader(open(config.DATA / "documents.csv", encoding="utf-8")) if r["split"] == "corpus"]
    X = [doc_text_for_classification(r["title"] + ". " + load_document(config.ROOT / r["path"])["text"]) for r in rows]
    y = [r["event_label"] for r in rows]
    groups = [r["deal_id"] for r in rows]
    return X, y, groups


def evaluate(n_splits=5):
    X, y, groups = load_labelled()
    X, y, groups = np.array(X, dtype=object), np.array(y), np.array(groups)
    preds, base = np.empty(len(y), dtype=object), np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = make_pipeline().fit(X[tr], y[tr]); preds[te] = m.predict(X[te])
        b = DummyClassifier(strategy="most_frequent").fit(X[tr], y[tr]); base[te] = b.predict(X[te])
    return {
        "accuracy": accuracy_score(y, preds), "macro_f1": f1_score(y, preds, average="macro"),
        "baseline_majority_accuracy": accuracy_score(y, base),
        "baseline_majority_macro_f1": f1_score(y, base, average="macro"),
        "report": classification_report(y, preds, zero_division=0),
    }


def train_and_save(path=None):
    X, y, _ = load_labelled()
    model = make_pipeline().fit(X, y)
    path = path or (config.MODELS_DIR / "doc_classifier.joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return model


def top_features(model, n=8):
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    return {c: list(names[np.argsort(clf.coef_[i])[-n:][::-1]]) for i, c in enumerate(clf.classes_)}
