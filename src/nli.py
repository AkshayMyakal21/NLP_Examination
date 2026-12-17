"""NLI cross-encoder: contradiction / entailment / neutral probabilities."""
from functools import lru_cache

import numpy as np

import config


@lru_cache(maxsize=2)
def get_nli(model_name=None):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name or config.NLI_MODEL, device="cpu")


def nli_probs(pairs, model_name=None, batch_size=16):
    """pairs = [(premise, hypothesis), ...] -> list of {contradiction, entailment, neutral}."""
    if not pairs:
        return []
    model = get_nli(model_name)
    id2label = {int(k): v.lower() for k, v in model.model.config.id2label.items()}
    probs = model.predict([(p[:2000], h[:1000]) for p, h in pairs], apply_softmax=True,
                          batch_size=batch_size, show_progress_bar=False)
    probs = np.atleast_2d(probs)
    return [{id2label[i]: float(row[i]) for i in range(len(row))} for row in probs]


def symmetric_contradiction(a, b, model_name=None):
    """Contradiction is symmetric in meaning, but the model is not: run both directions, keep the max."""
    p1, p2 = nli_probs([(a, b), (b, a)], model_name)
    return max(p1["contradiction"], p2["contradiction"]), (p1, p2)
