"""Investigation pipeline: route -> retrieve -> find conflicts -> generate -> verify -> report."""
import time

import config
from src.contradiction import find_conflicts
from src.extract import companies_in
from src.multihop import iterative_search
from src.verifier import check_support, verify_answer

MULTI_STEP_INTENTS = {"multi_hop", "contradiction", "relationship"}


def investigate(kb, question, strategy=None, use_multistep=True, include_synthetic=False, generate=True,
                k=None, rerank=None, max_context_words=None, llm_model=None):
    strategy = strategy or config.DEFAULT_STRATEGY
    t = {}
    t0 = time.time()
    ranked, trace = kb.search(question, strategy if strategy.startswith("adaptive") else strategy, k=k,
                              include_synthetic=include_synthetic, rerank=rerank, return_trace=True)
    intent = trace.get("intent")
    rounds = [{"round": 1, "query": question, "new_docs": sorted({kb.chunks[c]["doc_id"] for c, _ in ranked})}]
    # the gap check runs for every question
    if use_multistep:
        hits, rounds = iterative_search(kb, question, k=k, strategy=strategy, include_synthetic=include_synthetic,
                                        rerank=rerank)
    else:
        hits = kb.hits(ranked)
        for h in hits:
            h["round"] = 1
    t["retrieval_s"] = round(time.time() - t0, 2)

    t0 = time.time()
    dup = {d: m["duplicate_of"] for d, m in kb.docs.items() if m.get("duplicate_of")}
    conflicts = find_conflicts(hits, duplicate_of=dup)
    t["conflicts_s"] = round(time.time() - t0, 2)

    report = {"question": question, "intent": intent, "router": trace.get("router"), "plan": trace.get("plan"),
              "rounds": rounds, "evidence": hits, "conflicts": conflicts, "timings": t}
    if not generate:
        return report

    from src.generate import generate_answer
    t0 = time.time()
    gen = generate_answer(question, hits, max_words=max_context_words, model_name=llm_model)
    t["generation_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    ver = verify_answer(kb, question, gen["answer"], hits)
    t["verification_s"] = round(time.time() - t0, 2)
    report.update({"answer": gen["answer"], "citations": gen["citations"], "prompt_tokens": gen["prompt_tokens"],
                   "verification": ver})
    report.update(sections(question, hits, ver, conflicts, rounds))
    return report


def sections(question, hits, ver, conflicts, rounds):
    context = " ".join(h["text"] for h in hits)
    supported, inferences, unsupported = [], [], []
    for c in ver.get("claims", []):
        if c["label"] == "SUPPORTED":
            supported.append(c)
        elif c["label"] == "REFUTED":
            unsupported.append({**c, "why": "contradicted by the evidence"})
        else:
            lex, why = check_support(c["claim"], context)
            # facts present across passages, but no single passage entails the sentence -> inference
            docs_used = {h["doc_id"] for h in hits if any(w.lower() in h["text"].lower()
                                                           for w in companies_in(c["claim"]))}
            if lex == "SUPPORTED" and len(docs_used) >= 2:
                inferences.append({**c, "combined_from": sorted(docs_used)})
            else:
                unsupported.append({**c, "why": "; ".join(why) or "not stated in the evidence"})

    missing = []
    for g in rounds[-1].get("gaps", []) or []:          # only gaps still open after the LAST round
        if g and "no new evidence" not in g:
            missing.append(f"retrieval gap still open: {g}")
    ev_comp = set(companies_in(context))
    for comp in companies_in(question):
        if comp not in ev_comp:
            missing.append(f"no evidence about {comp}")
    for u in unsupported:
        missing.append(f"unsupported answer sentence: \"{u['claim']}\" ({u['why']})")
    if ver.get("verdict") == "ABSTAINED":
        missing.append("the system abstained: the retrieved documents do not contain the answer")

    genuine = [c for c in conflicts if c["label"] == "genuine"]
    explained = [c for c in conflicts if c["label"] != "genuine"]
    reasons = []
    conf = ver.get("confidence")
    if genuine:
        reasons.append(f"{len(genuine)} genuine contradiction(s) between sources")
    if any(h.get("synthetic") for h in hits):
        reasons.append("evidence contains declared SYNTHETIC test documents")
    srcs = {h["doc_id"] for h in hits}
    if len(srcs) == 1:
        reasons.append("all evidence from a single document")
    if unsupported:
        reasons.append(f"{len(unsupported)} answer sentence(s) not supported")
    if inferences:
        reasons.append(f"{len(inferences)} sentence(s) are inferences across documents, not stated facts")
    level = ("high" if conf is not None and conf >= 0.8 and not genuine and not unsupported else
             "low" if conf is None or conf < 0.5 or genuine else "medium")
    return {"supported_facts": supported, "inferences": inferences, "genuine_conflicts": genuine,
            "explained_differences": explained, "missing": missing,
            "uncertainty": {"level": level, "confidence": conf, "reasons": reasons}}


def report_markdown(rep):
    """Human-readable report (used by the UI)."""
    L = [f"### Answer\n{rep.get('answer', '(generation off)')}\n"]
    v = rep.get("verification", {})
    if v:
        u = rep["uncertainty"]
        L.append(f"**Verifier:** {v['verdict']} · confidence {u['confidence']} ({u['level']}) · action: {v['action']}\n")
    L.append(f"**Route:** intent = `{rep['intent']}` ({rep['router']}), retrieval rounds = {len(rep['rounds'])}\n")
    for r in rep["rounds"]:
        extra = f" · gaps: {', '.join(r.get('gaps') or []) or 'none'}" if len(rep["rounds"]) > 1 else ""
        L.append(f"- round {r['round']}: `{r['query'][:110]}` → {len(r['new_docs'])} docs{extra}")

    def src(e):
        return f"`{e['doc_id']}` ({e['source']}, {e['date'] or 'n.d.'})"
    L.append("\n### 1. Supported facts")
    L += [f"- {c['claim']}  \n  ↳ {src(c['evidence'])}: “{c['evidence']['sentence'][:220]}” (entailment {c['entailment']})"
          for c in rep.get("supported_facts", [])] or ["- none"]
    L.append("\n### 2. Conflicting evidence")
    for c in rep.get("genuine_conflicts", []):
        L.append(f"- **GENUINE CONTRADICTION**: “{c['a']['text'][:160]}” {src(c['a'])}  \n  vs “{c['b']['text'][:160]}” {src(c['b'])}  \n  ↳ {c['reasons'][-1]}")
    for c in rep.get("explained_differences", [])[:6]:
        L.append(f"- explained difference (**{c['label']}**): “{c['a']['text'][:120]}” {src(c['a'])} vs “{c['b']['text'][:120]}” {src(c['b'])}  \n  ↳ {c['reasons'][-1]}")
    if not rep.get("genuine_conflicts") and not rep.get("explained_differences"):
        L.append("- none found")
    L.append("\n### 3. Inferences (combined from several documents, not stated directly)")
    L += [f"- {c['claim']}  \n  ↳ combined from {', '.join(c['combined_from'])}" for c in rep.get("inferences", [])] or ["- none"]
    L.append("\n### 4. Missing information")
    L += [f"- {m}" for m in rep.get("missing", [])] or ["- none"]
    L.append("\n### 5. Uncertainty")
    u = rep.get("uncertainty", {})
    L.append(f"- level: **{u.get('level')}**, confidence {u.get('confidence')}")
    L += [f"- {r}" for r in u.get("reasons", [])]
    L.append("\n### Evidence passages")
    for i, h in enumerate(rep["evidence"], 1):
        syn = " ⚠️ SYNTHETIC" if h.get("synthetic") else ""
        L.append(f"**[{i}]** {src(h)} · round {h.get('round', 1)}{syn}  \n{h['text'][:400]}…")
    return "\n".join(L)
