"""Answer metrics: key-fact recall, semantic similarity, abstention."""
import re

import numpy as np

from src.extract import companies_in
from src.verifier import ABSTAIN_PHRASES

DECISION_WORDS = ["cleared", "blocked", "prohibited", "prevented", "conditional", "unconditional", "commitments",
                  "abandoned", "cancelled", "referred", "phase 2", "in-depth", "fine", "penalty", "sell", "approved",
                  "concerns", "waived", "undertakings"]
MONTHS = "january february march april may june july august september october november december".split()


def key_facts(reference):
    ref = reference.lower()
    facts = set(re.findall(r"\d+(?:\.\d+)?", ref))
    facts |= {m for m in MONTHS if m in ref}
    facts |= {c.lower() for c in companies_in(reference)}
    facts |= {w for w in DECISION_WORDS if w in ref}
    if re.search(r"\b(european commission|the commission|\bec\b|eu)\b", ref):
        facts.add("<EC>")
    if re.search(r"\b(cma|competition and markets)\b", ref):
        facts.add("<CMA>")
    return facts


def key_fact_recall(answer, reference):
    facts = key_facts(reference)
    if not facts:
        return None
    a = answer.lower()
    ans_comp = {c.lower() for c in companies_in(answer)}
    found = 0
    for f in facts:
        if f == "<EC>":
            found += bool(re.search(r"european commission|the commission|\bec\b|\beu\b", a))
        elif f == "<CMA>":
            found += bool(re.search(r"\bcma\b|competition and markets", a))
        elif f in ans_comp or f in a:
            found += 1
    return found / len(facts)


def abstained(answer):
    return any(p in answer.lower() for p in ABSTAIN_PHRASES)


def semantic_sim(answers, references):
    from src.retrieval.dense import get_encoder
    import config
    enc = get_encoder(config.EMBEDDING_MODEL)
    a = enc.encode(list(answers), normalize_embeddings=True)
    r = enc.encode(list(references), normalize_embeddings=True)
    return [float(x) for x in np.sum(a * r, axis=1)]
