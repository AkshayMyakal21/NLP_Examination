"""Answer verifier: evidence selection + NLI per claim, re-retrieval and abstention."""
import re

import numpy as np

import config
from src.extract import companies_in
from src.nli import nli_probs
from src.preprocess import split_sentences      # splits only before a capital/digit: "Inc. of VMware" stays whole

CLAIM_REGULATORS = [("EC", re.compile(r"\b(european commission|the commission|\bec\b|\beu\b)", re.I)),
                    ("CMA", re.compile(r"\b(cma|competition and markets authority|uk regulator)\b", re.I)),
                    ("OTHER", re.compile(r"\b(ftc|samr|doj|department of justice|japan\w*|china\w*|"
                                         r"competition appeal tribunal|\bcat\b|korea\w*|us regulator)\b", re.I))]


def regulators_in(claim):
    return {name for name, pat in CLAIM_REGULATORS if pat.search(claim)}


def source_regulator(source):
    s = (source or "").lower()
    return "EC" if "commission" in s else "CMA" if ("cma" in s or "competition and markets" in s) else "OTHER"


def select_evidence(claim, hits, n=None):
    """Topic guard (shared company) + relevance ranking with the cross-encoder reranker -> top-n premises."""
    from src.kb import get_reranker
    n = n or config.VERIFIER_TOP_SENTENCES
    prem = premises_from(hits)
    comps = set(companies_in(claim))
    if comps:
        # a deal is identified by both parties
        need = min(2, len(comps))
        prem = [p for p in prem if len(comps & set(companies_in(p[0]))) >= need]
    if not prem:
        return []
    scores = get_reranker().predict([(claim, p) for p, _ in prem], show_progress_bar=False)
    order = sorted(range(len(prem)), key=lambda i: -scores[i])
    return [prem[i] for i in order[:n]]

STOPWORDS = set("the a an is was were in of and to it its has have had does do did for on at by with as be are this that "
                "which who what when how there their not no yes also than then from into under after before about "
                "would could should will may can".split())
ABSTAIN_PHRASES = ["don't know", "do not know", "not enough information", "not mentioned", "not specified",
                   "not provided", "no information", "does not contain", "doesn't contain", "cannot be determined"]
_SENT = re.compile(r"(?<=[.!?])\s+")


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def check_support(answer, context):
    """Lexical support check. Returns (status, reasons)."""
    a = answer.lower()
    if any(p in a for p in ABSTAIN_PHRASES):
        return "ABSTAINED", []
    ctx = context.lower()
    reasons = []
    nums = [n for n in re.findall(r"\d+(?:\.\d+)?", re.sub(r"\[\d+\]", "", a)) if n not in ctx]
    if nums:
        reasons.append(f"new numbers {nums}")
    no_brackets = re.sub(r"\([^)]*\)|\[[^]]*\]", "", answer)
    names = [w for w in re.findall(r"(?<!^)(?<![.!?] )\b[A-Z][a-zA-Z]+\b", no_brackets) if w.lower() not in ctx]
    if names:
        reasons.append(f"new names {names}")
    words = [w for w in tokenize(a) if w not in STOPWORDS and len(w) > 3 and not w.isdigit()]
    overlap = float(np.mean([w[:5] in ctx for w in words])) if words else 1.0
    if overlap < 0.5:
        reasons.append(f"word overlap only {overlap:.0%}")
    return ("UNSUPPORTED" if reasons else "SUPPORTED"), reasons


def split_claims(answer):
    """Answer -> atomic sentences without citation markers."""
    text = re.sub(r"\s*\[\d+(?:,\s*\d+)*\]", "", answer)
    return [s.strip() for s in split_sentences(text) if len(s.split()) >= 3]


def premises_from(hits):
    """Evidence units for NLI: every sentence, plus pairs of neighbouring sentences (facts often span two)."""
    out = []
    for h in hits:
        sents = [s.strip() for s in split_sentences(h["text"]) if len(s.split()) >= 4]
        for i, s in enumerate(sents):
            out.append((s, h))
            if i + 1 < len(sents):
                out.append((s + " " + sents[i + 1], h))
    return out


def verify_claim(claim, hits, support_thr=None, contra_thr=None, lexical_guard=True, select=True, n=None):
    support_thr = config.SUPPORT_THRESHOLD if support_thr is None else support_thr
    contra_thr = config.CONTRADICTION_THRESHOLD if contra_thr is None else contra_thr
    prem = select_evidence(claim, hits, n) if select else premises_from(hits)
    if not prem:
        return {"claim": claim, "label": "NOT_ENOUGH_INFO", "entailment": 0.0, "contradiction": 0.0, "evidence": None,
                "reasons": ["no evidence retrieved"]}
    probs = nli_probs([(p, claim) for p, _ in prem])
    e = np.array([p["entailment"] for p in probs]); c = np.array([p["contradiction"] for p in probs])
    ie, ic = int(e.argmax()), int(c.argmax())
    reasons = []
    if e[ie] >= support_thr and e[ie] >= c[ic]:
        label, best = "SUPPORTED", ie
        if lexical_guard:
            status, why = check_support(claim, " ".join(h["text"] for h in hits))
            if status == "UNSUPPORTED" and any(r.startswith(("new numbers", "new names")) for r in why):
                label = "NOT_ENOUGH_INFO"
                reasons += why
    elif c[ic] >= contra_thr:
        label, best = "REFUTED", ic
        regs = regulators_in(claim)
        if select and regs and source_regulator(prem[ic][1]["source"]) not in regs:
            label, best = "NOT_ENOUGH_INFO", ie
            reasons.append(f"contradicting text is from {prem[ic][1]['source']}, the claim is about {sorted(regs)}")
    else:
        label, best = "NOT_ENOUGH_INFO", ie
    p_text, h = prem[best]
    reasons.append(f"entailment {e[ie]:.2f}, contradiction {c[ic]:.2f}")
    return {"claim": claim, "label": label, "entailment": round(float(e[ie]), 3), "contradiction": round(float(c[ic]), 3),
            "evidence": {"sentence": p_text, "doc_id": h["doc_id"], "source": h["source"], "date": h["date"]},
            "reasons": reasons}


def verify_claim_with_retrieval(kb, claim, k=None, re_retrieve=True):
    """Claim -> retrieve evidence -> NLI. If NOT_ENOUGH_INFO, re-retrieve deeper once."""
    k = k or config.TOP_K
    hits = kb.hits(kb.search(claim, "hybrid", k=k))
    r = verify_claim(claim, hits)
    r["rounds"] = 1
    if re_retrieve and r["label"] == "NOT_ENOUGH_INFO":
        more = kb.hits(kb.search(claim, "dense", k=2 * k))
        seen = {h["chunk_id"] for h in hits}
        extra = [h for h in more if h["chunk_id"] not in seen]
        if extra:
            r2 = verify_claim(claim, hits + extra)
            r2["rounds"] = 2
            if r2["label"] != "NOT_ENOUGH_INFO":
                r = r2
    return r


def verify_answer(kb, question, answer, hits, re_retrieve=True):
    """Verify a generated answer. Returns per-claim verdicts, overall verdict and confidence."""
    if any(p in answer.lower() for p in ABSTAIN_PHRASES):
        return {"verdict": "ABSTAINED", "claims": [], "confidence": None, "action": "system abstained",
                "lexical": ("ABSTAINED", [])}
    claims = split_claims(answer) or [answer]
    # short answers get the question in front, so NLI sees a full statement
    claims = [c if len(c.split()) >= 6 else f"{question} {c}" for c in claims]
    results = []
    for cl in claims:
        r = verify_claim(cl, hits)
        r["re_retrieved"] = False
        if re_retrieve and r["label"] == "NOT_ENOUGH_INFO":
            extra = [h for h in kb.hits(kb.search(cl, "hybrid", k=config.TOP_K)) if h["chunk_id"] not in {x["chunk_id"] for x in hits}]
            if extra:
                r2 = verify_claim(cl, hits + extra)
                if r2["label"] != "NOT_ENOUGH_INFO":
                    r2["re_retrieved"] = True
                    r2["new_evidence"] = [h["doc_id"] for h in extra]
                    r = r2
        results.append(r)
    n = len(results)
    sup = sum(r["label"] == "SUPPORTED" for r in results)
    ref = sum(r["label"] == "REFUTED" for r in results)
    confidence = round(float(np.mean([r["entailment"] for r in results])), 3)
    if ref:
        verdict, action = "CONTRADICTED", "answer conflicts with the evidence: show evidence, do not trust the answer"
    elif sup == n:
        verdict, action = "SUPPORTED", "answer accepted"
    elif sup / n >= 0.5:
        verdict, action = "PARTIALLY_SUPPORTED", "unsupported sentences are marked as uncertain"
    else:
        verdict, action = "UNSUPPORTED", "abstain: the documents do not support this answer"
    lexical = check_support(answer, " ".join(h["text"] for h in hits))
    return {"verdict": verdict, "claims": results, "confidence": confidence, "action": action, "lexical": lexical}
