r"""Streamlit user interface.

  .\.venv\Scripts\streamlit run streamlit_app.py   -> http://localhost:8501
"""
import html
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import config  # noqa: E402

st.set_page_config(page_title="Merger Investigation System", page_icon="🔎", layout="wide")

STRATEGIES = ["adaptive_bert", "adaptive", "hybrid", "bm25", "tfidf", "dense", "graph"]
STRATEGY_HELP = {"adaptive_bert": "BERT router (default)", "adaptive": "rule router",
                 "hybrid": "BM25 + dense + reranker", "bm25": "keywords, from scratch", "tfidf": "keywords, baseline",
                 "dense": "meaning (MiniLM + FAISS)", "graph": "company relations"}
EXAMPLES = [
    "Did the EU and UK regulators approve Microsoft's acquisition of Activision on the same terms?",
    "Was the Broadcom/VMware deal worth $61 billion or $69 billion?",
    "The company that bought Mellanox later tried to buy which chip designer, and what happened?",
    "Why was the CMA worried about Adobe buying Figma?",
    "What does ABK stand for in the CMA's Microsoft/Activision decision?",
    "Who is the CEO of Broadcom?",
]
VERDICT = {
    "SUPPORTED": ("#16a34a", "Every answer sentence is backed by a passage"),
    "PARTIALLY_SUPPORTED": ("#d97706", "Some sentences are backed, some are not"),
    "UNSUPPORTED": ("#dc2626", "Withheld: the evidence does not back the answer"),
    "CONTRADICTED": ("#dc2626", "The evidence contradicts part of the answer"),
    "ABSTAINED": ("#64748b", "The documents do not contain the answer"),
}
LABEL = {"genuine": "#dc2626", "entity": "#2563eb", "period": "#7c3aed", "scope": "#d97706",
         "terminology": "#16a34a", "consistent": "#64748b", "no_conflict": "#64748b",
         "SUPPORTED": "#16a34a", "REFUTED": "#dc2626", "NOT_ENOUGH_INFO": "#64748b"}
LABEL_TEXT = {"genuine": "both cannot be true", "entity": "different regulators", "period": "different points in time",
              "scope": "different measures", "terminology": "same thing, different words",
              "consistent": "no conflict", "no_conflict": "no conflict"}

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {--ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --blue:#2563eb; --indigo:#4f46e5; --teal:#0d9488; --card:#ffffff;}
html, body, [class*="css"], .stMarkdown, .stTextArea, .stButton, .stSelectbox, button, input, textarea {font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;}
[data-testid="stIconMaterial"] {font-family: 'Material Symbols Rounded' !important;}
.stApp {background: radial-gradient(1200px 600px at 100% -10%, #dbeafe 0%, transparent 60%), radial-gradient(900px 500px at -10% 110%, #ccfbf1 0%, transparent 55%), #f6f8fc;}
.block-container {padding-top: 1.2rem; padding-bottom: 4rem; max-width: 1200px;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stAppDeployButton"], footer {display: none;}

/* top navigation + brand bar */
header[data-testid="stHeader"] {background: #0b1324 !important; height: 3.4rem; box-shadow: 0 2px 10px rgba(2,6,23,.25);}
header[data-testid="stHeader"] a, header[data-testid="stHeader"] span, header[data-testid="stHeader"] p {color: #cbd5e1 !important;}
header[data-testid="stHeader"] a:hover {background: rgba(255,255,255,.08) !important; border-radius: 10px;}
header[data-testid="stHeader"] a[aria-current="page"], header[data-testid="stHeader"] a[aria-current="page"] * {color: #fff !important; font-weight: 700;}
header[data-testid="stHeader"] a[aria-current="page"] {background: linear-gradient(90deg, rgba(59,130,246,.95), rgba(20,184,166,.85)) !important; border-radius: 10px;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {display: none;}
.block-container {padding-top: 4.6rem !important;}
.topbar {display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px; background: linear-gradient(120deg, #0b1324, #111c36 60%, #0f2a3a); border-radius: 18px; padding: 14px 18px; margin-bottom: 16px; box-shadow: 0 10px 28px rgba(2,6,23,.18);}
.brand {display: flex; gap: 12px; align-items: center;}
.brand .logo {width: 42px; height: 42px; border-radius: 12px; background: linear-gradient(135deg, #3b82f6, #14b8a6); display: grid; place-items: center; font-size: 1.3rem; box-shadow: 0 6px 18px rgba(20,184,166,.35);}
.brand .t {font-weight: 800; font-size: 1.05rem; color: #fff; letter-spacing: -.01em; line-height: 1.2;}
.brand .s {font-size: .74rem; color: #94a3b8; margin-top: 2px;}
.kpis {display: flex; flex-wrap: wrap; gap: 8px;}
.kpi {background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.1); border-radius: 12px; padding: 6px 12px; min-width: 78px;}
.kpi b {display: block; color: #fff; font-size: .98rem; font-weight: 800;}
.kpi span {color: #94a3b8; font-size: .66rem; text-transform: uppercase; letter-spacing: .08em;}
.side-h {font-size: .66rem; text-transform: uppercase; letter-spacing: .12em; color: #64748b; font-weight: 700; margin: 22px 0 8px;}

/* hero */
.hero {position: relative; overflow: hidden; background: linear-gradient(120deg, #0f1f4b 0%, #1d4ed8 52%, #0d9488 100%); border-radius: 22px; padding: 28px 32px 24px; margin-bottom: 20px; box-shadow: 0 18px 40px rgba(29,78,216,.25);}
.hero:before, .hero:after {content: ""; position: absolute; border-radius: 50%; background: rgba(255,255,255,.08);}
.hero:before {width: 320px; height: 320px; right: -80px; top: -140px;}
.hero:after {width: 200px; height: 200px; right: 140px; bottom: -120px; background: rgba(255,255,255,.06);}
.hero .eyebrow {display: inline-block; font-size: .7rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: #a5f3fc; background: rgba(255,255,255,.1); padding: 4px 10px; border-radius: 999px; margin-bottom: 10px;}
.hero h1 {color: #fff; font-size: 1.9rem; font-weight: 800; margin: 0; letter-spacing: -.02em; padding: 0; line-height: 1.15;}
.hero p {color: #dbeafe; margin: .45rem 0 0; font-size: .98rem; max-width: 780px; line-height: 1.55;}
.chips {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; position: relative; z-index: 1;}
.chip {background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.18); color: #fff; border-radius: 999px; padding: 5px 12px; font-size: .8rem; backdrop-filter: blur(4px);}
.chip b {font-weight: 800; margin-right: 4px;}

/* how it works */
.how {display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 6px 0 8px;}
.how .c {background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 16px; box-shadow: 0 4px 14px rgba(15,23,42,.04); position: relative;}
.how .i {width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; font-size: 1.15rem; margin-bottom: 10px;}
.how .n {position: absolute; top: 14px; right: 14px; font-size: .7rem; font-weight: 800; color: #cbd5e1;}
.how .h {font-weight: 700; color: var(--ink); font-size: .95rem;}
.how .d {color: var(--muted); font-size: .8rem; line-height: 1.45; margin-top: 4px;}
@media (max-width: 900px) {.how {grid-template-columns: 1fr 1fr;}}

/* inputs */
[data-testid="stTextAreaRootElement"], [data-testid="stTextInputRootElement"] {border-radius: 14px !important; background: #fff !important; border: 1.5px solid var(--line) !important; box-shadow: 0 4px 14px rgba(15,23,42,.05);}
[data-testid="stTextAreaRootElement"]:focus-within, [data-testid="stTextInputRootElement"]:focus-within {border-color: var(--blue) !important; box-shadow: 0 0 0 4px rgba(37,99,235,.12);}
textarea {font-size: 1.02rem !important; background: #fff !important;}
button[data-variant="pills"] {background: #fff; border: 1px solid #dbe3f0; border-radius: 999px; color: #1e3a8a; font-size: .82rem; box-shadow: 0 1px 2px rgba(15,23,42,.04); transition: all .15s;}
button[data-variant="pills"]:hover {border-color: var(--blue); background: #eff6ff;}
button[data-variant="pills"][aria-checked="true"] {background: linear-gradient(90deg, #2563eb, #0d9488); color: #fff !important; border-color: transparent;}
button[data-variant="pills"][aria-checked="true"] * {color: #fff !important;}
button[data-variant="pills"][aria-checked="true"]:hover {background: linear-gradient(90deg, #1d4ed8, #0f766e);}
button[data-testid="stBaseButton-primary"] {background: linear-gradient(90deg, #2563eb, #4f46e5 55%, #0d9488); border: none; border-radius: 12px; font-weight: 700; padding: .6rem 1.6rem; box-shadow: 0 8px 20px rgba(37,99,235,.3); transition: transform .1s, box-shadow .15s;}
button[data-testid="stBaseButton-primary"]:hover {transform: translateY(-1px); box-shadow: 0 12px 26px rgba(37,99,235,.38);}
button[data-testid="stBaseButton-primary"]:disabled {background: #cbd5e1; box-shadow: none; color: #fff;}
[data-testid="stExpander"] details {background: #fff; border-radius: 14px; border: 1px solid var(--line);}
[data-testid="stWidgetLabel"] p {font-weight: 600; color: #334155;}

/* tabs as segmented control */
.stTabs [data-baseweb="tab-list"] {gap: 4px; background: #eef2f7; padding: 5px; border-radius: 14px; flex-wrap: wrap;}
.stTabs [data-baseweb="tab"] {background: transparent; border-radius: 10px; padding: 7px 14px; height: auto; border: none;}
.stTabs [aria-selected="true"] {background: #fff; box-shadow: 0 2px 8px rgba(15,23,42,.08);}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

/* results */
.stats {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 8px 0 14px;}
.stat {background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 14px 16px; box-shadow: 0 4px 14px rgba(15,23,42,.04); border-top: 4px solid var(--a, #2563eb);}
.stat .l {font-size: .68rem; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); font-weight: 700;}
.stat .v {font-size: 1.45rem; font-weight: 800; color: var(--ink); margin-top: 4px; letter-spacing: -.02em;}
.stat .x {font-size: .75rem; color: var(--muted); margin-top: 2px;}
.pipe {display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 2px 0 18px;}
.step {background: #fff; border: 1px solid var(--line); color: #1e3a8a; border-radius: 999px; padding: 6px 14px; font-size: .8rem; font-weight: 700; box-shadow: 0 1px 3px rgba(15,23,42,.05);}
.step i {font-style: normal; color: var(--teal); font-weight: 600; margin-left: 6px;}
.step.hot {background: #1d4ed8; color: #fff; border-color: #1d4ed8;} .step.hot i {color: #a5f3fc;}
.arr {color: #94a3b8;}
.pill {display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 800; font-size: .72rem; color: #fff; letter-spacing: .06em;}
.answer {background: #fff; border: 1px solid var(--line); border-radius: 20px; padding: 22px 26px; margin: 4px 0 10px; box-shadow: 0 12px 30px rgba(15,23,42,.08); position: relative; overflow: hidden;}
.answer:before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 6px; background: var(--c);}
.answer .head {display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 12px;}
.answer .head .lbl {font-size: .7rem; font-weight: 800; letter-spacing: .12em; color: var(--muted); text-transform: uppercase; margin-right: 4px;}
.answer .head span.e {color: var(--muted); font-size: .85rem;}
.answer .body {font-size: 1.15rem; line-height: 1.75; color: var(--ink);}
.card {background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 14px 18px; margin-bottom: 10px; box-shadow: 0 2px 8px rgba(15,23,42,.03);}
.card .h {display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; font-size: .8rem; color: #475569;}
.card .t {color: #1e293b; font-size: .94rem; line-height: 1.6;}
.quote {border-left: 3px solid #93c5fd; background: #f8fbff; border-radius: 0 8px 8px 0; padding: 8px 12px; color: #334155; font-style: italic; margin-top: 8px; font-size: .9rem;}
.num {background: var(--ink); color: #fff; border-radius: 7px; padding: 2px 8px; font-weight: 800; font-size: .72rem;}
.src {border-radius: 7px; padding: 2px 9px; font-weight: 700; font-size: .72rem;}
.ec {background: #dbeafe; color: #1e40af;} .cma {background: #ffe4e6; color: #9f1239;}
.syn {background: #fef3c7; color: #92400e;} .oth {background: #f1f5f9; color: #334155;}
.vs {display: grid; grid-template-columns: 1fr 1fr; gap: 10px;}
.vs .card {background: #f8fafc; box-shadow: none;}
.empty {background: rgba(255,255,255,.6); border: 1.5px dashed #cbd5e1; border-radius: 14px; padding: 18px; color: var(--muted); font-size: .9rem; text-align: center;}
.result {border-radius: 18px; padding: 20px 24px; color: #fff; margin: 12px 0 14px; box-shadow: 0 12px 28px rgba(15,23,42,.15);}
.result .big {font-size: 1.6rem; font-weight: 800; letter-spacing: .02em;}
.result .sub {opacity: .92; font-size: .92rem; margin-top: 2px;}
[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stLayoutWrapper"] > div[style*="border"] {background: #fff; border-radius: 16px;}
</style>""", unsafe_allow_html=True)


def esc(text):
    """Escape for HTML; keep **bold** from the LLM; stop '$' being read as LaTeX."""
    t = html.escape(str(text or ""))
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return t.replace("$", "&#36;").replace("\n", "<br>")


def show(html_text):
    st.markdown(html_text, unsafe_allow_html=True)


def pill(text, colour):
    return f'<span class="pill" style="background:{colour}">{esc(text)}</span>'


def src_tag(source, synthetic=False):
    if synthetic:
        return '<span class="src syn">⚠ SYNTHETIC</span>'
    cls = "ec" if "European" in (source or "") else "cma" if "CMA" in (source or "") else "oth"
    name = "EC" if cls == "ec" else "UK CMA" if cls == "cma" else (source or "uploaded")
    return f'<span class="src {cls}">{esc(name)}</span>'


ACCENTS = ["#2563eb", "#0d9488", "#7c3aed", "#d97706", "#db2777"]


def stats(items):
    cells = "".join(f'<div class="stat" style="--a:{ACCENTS[i % len(ACCENTS)]}"><div class="l">{esc(l)}</div>'
                    f'<div class="v">{esc(v)}</div>{f"<div class=x>{esc(x)}</div>" if x else ""}</div>'
                    for i, (l, v, x) in enumerate(items))
    show(f'<div class="stats">{cells}</div>')


def hero(title, text, eyebrow="Multi-document investigation", chips=None):
    chip_html = "".join(f'<span class="chip"><b>{esc(v)}</b>{esc(k)}</span>' for v, k in (chips or []))
    show(f'<div class="hero"><span class="eyebrow">{esc(eyebrow)}</span><h1>{esc(title)}</h1><p>{esc(text)}</p>'
         f'{f"<div class=chips>{chip_html}</div>" if chips else ""}</div>')


def empty(text):
    show(f'<div class="empty">{esc(text)}</div>')


@st.cache_resource(show_spinner="Loading knowledge base and models (first start only) ...")
def load_kb():
    from src.kb import KnowledgeBase
    return KnowledgeBase.load()


KB = load_kb()

# ---------------------------------------------------------------- top bar (shown on every page)
def topbar():
    real = [d for d in KB.docs.values() if not d["synthetic"]]
    deals = len({d.get("deal_id") for d in real if d.get("deal_id")})
    llm = config.LLM_MODEL.split("/")[-1].replace("-Instruct", "")
    items = [(len(real), "documents"), (len(KB.chunks), "passages"), (deals, "deals"),
             (len(KB.docs) - len(real), "test docs"), ("BERT" if KB.learned_router else "rules", "router"),
             (llm, "answers"), ("DeBERTa-xs", "NLI")]
    show('<div class="topbar"><div class="brand"><div class="logo">🔎</div><div><div class="t">Merger Investigation</div>'
         '<div class="s">EU &amp; UK competition regulators · big tech deals</div></div></div><div class="kpis">'
         + "".join(f'<div class="kpi"><b>{esc(v)}</b><span>{esc(k)}</span></div>' for v, k in items) + "</div></div>")


# ---------------------------------------------------------------- 1. investigate
def show_report(rep):
    v = rep.get("verification") or {}
    u = rep.get("uncertainty") or {}
    t = rep["timings"]
    conf = u.get("confidence")
    stats([("intent", rep["intent"] or "no router", "chosen by the router" if rep["intent"] else "strategy without router"),
           ("retrieval rounds", len(rep["rounds"]), "multi-step" if len(rep["rounds"]) > 1 else "single step"),
           ("evidence passages", len(rep["evidence"]), f"{len({h['doc_id'] for h in rep['evidence']})} documents"),
           ("confidence", "-" if conf is None else f"{conf:.2f}", f"level: {u['level']}" if u else ""),
           ("total time", f"{sum(t.values()):.0f} s", "on CPU")])
    steps = [("Route", None), ("Retrieve", t.get("retrieval_s")), ("Conflicts", t.get("conflicts_s")),
             ("Generate", t.get("generation_s")), ("Verify", t.get("verification_s"))]
    slowest = max((s or 0) for _, s in steps)
    show('<div class="pipe">' + '<span class="arr">→</span>'.join(
        f'<span class="step{" hot" if s and s == slowest else ""}">{n}{f"<i>{s:.1f} s</i>" if s is not None else ""}</span>'
        for n, s in steps) + "</div>")

    if "answer" in rep:
        colour, expl = VERDICT.get(v.get("verdict"), ("#64748b", ""))
        show(f'<div class="answer" style="--c:{colour}"><div class="head"><span class="lbl">Answer</span>'
             f'{pill(v.get("verdict", "").replace("_", " "), colour)}'
             f'<span class="e">{esc(expl)}</span></div><div class="body">{esc(rep["answer"])}</div></div>')
        if v.get("verdict") in ("UNSUPPORTED", "ABSTAINED"):
            st.warning("The system withholds this answer instead of guessing.", icon=":material/block:")
        if rep.get("citations"):
            st.caption("Cited: " + " · ".join(dict.fromkeys(rep["citations"])))

    genuine = rep.get("genuine_conflicts", [c for c in rep["conflicts"] if c["label"] == "genuine"])
    explained = rep.get("explained_differences", [c for c in rep["conflicts"] if c["label"] != "genuine"])
    tabs = st.tabs([f":material/check_circle: Supported facts · {len(rep.get('supported_facts', []))}",
                    f":material/warning: Conflicts · {len(genuine)}/{len(explained)}",
                    f":material/hub: Inferences · {len(rep.get('inferences', []))}",
                    f":material/help: Missing · {len(rep.get('missing', []))}",
                    ":material/speed: Uncertainty",
                    f":material/description: Evidence · {len(rep['evidence'])}",
                    ":material/route: Route"])
    with tabs[0]:
        for c in rep.get("supported_facts", []):
            e = c["evidence"]
            show(f'<div class="card"><div class="h">{pill("SUPPORTED", LABEL["SUPPORTED"])} {src_tag(e["source"])}'
                 f'<span>{esc(e["doc_id"])} · {esc(e["date"] or "n.d.")} · entailment {c["entailment"]}</span></div>'
                 f'<div class="t">{esc(c["claim"])}</div><div class="quote">“{esc(e["sentence"][:320])}”</div></div>')
        if not rep.get("supported_facts"):
            empty("No answer sentence is entailed by a single passage.")
    with tabs[1]:
        if genuine or explained:
            st.caption("Genuine = both statements cannot be true. Explained = they differ for a reason "
                       "(another regulator, another date, another measure, other words).")
        for c in genuine + explained[:8]:
            col = LABEL.get(c["label"], "#64748b")
            side = lambda s: (f'<div class="card"><div class="h">{src_tag(s["source"], s.get("synthetic"))}'
                              f'<span>{esc(s["doc_id"])} · {esc(s["date"] or "n.d.")}</span></div>'
                              f'<div class="t">“{esc(s["text"][:260])}”</div></div>')
            show(f'<div class="card" style="border-left:5px solid {col}"><div class="h">{pill(c["label"].upper(), col)}'
                 f'<span>{esc(LABEL_TEXT.get(c["label"], ""))}</span></div><div class="vs">{side(c["a"])}{side(c["b"])}</div>'
                 f'<div class="t">↳ <b>{esc(c["reasons"][-1])}</b></div></div>')
        if not genuine and not explained:
            empty("No conflicting statements between the retrieved documents.")
    with tabs[2]:
        for c in rep.get("inferences", []):
            show(f'<div class="card"><div class="h">{pill("INFERENCE", "#7c3aed")}<span>combined from '
                 f'{esc(", ".join(c["combined_from"]))}</span></div><div class="t">{esc(c["claim"])}</div></div>')
        if not rep.get("inferences"):
            empty("No inferences across documents.")
    with tabs[3]:
        for x in rep.get("missing", []):
            show(f'<div class="card"><div class="t">{esc(x)}</div></div>')
        if not rep.get("missing"):
            empty("Nothing missing.")
    with tabs[4]:
        if u:
            colour = {"high": "#16a34a", "medium": "#d97706", "low": "#dc2626"}.get(u.get("level"), "#64748b")
            show(f'<div class="card"><div class="h">{pill(str(u.get("level")).upper(), colour)}'
                 f'<span>confidence {"-" if conf is None else f"{conf:.2f}"}</span></div>'
                 + "".join(f'<div class="t">• {esc(r)}</div>' for r in u.get("reasons", []))
                 + ("" if u.get("reasons") else '<div class="t">No warning signs.</div>') + "</div>")
        else:
            empty("Answer generation was off.")
    with tabs[5]:
        for i, h in enumerate(rep["evidence"], 1):
            show(f'<div class="card"><div class="h"><span class="num">{i}</span>{src_tag(h["source"], h.get("synthetic"))}'
                 f'<span>{esc(h["doc_id"])} · {esc(h["date"] or "n.d.")} · round {h.get("round", 1)}</span></div>'
                 f'<div class="t">{esc(h["text"][:650])}</div></div>')
    with tabs[6]:
        plan = rep.get("plan")
        if isinstance(plan, dict) and plan.get("retrievers"):
            plan = " + ".join(plan["retrievers"])
        show(f'<div class="card"><div class="t">Router <b>{esc(rep["router"] or "none")}</b> → intent '
             f'<b>{esc(rep["intent"] or "-")}</b>{f" → plan <b>{esc(plan)}</b>" if plan else ""}</div></div>')
        st.dataframe(pd.DataFrame([{"round": r["round"], "query": r["query"], "documents": len(r["new_docs"]),
                                    "gaps": ", ".join(r.get("gaps") or []) or "-"} for r in rep["rounds"]]),
                     hide_index=True, width="stretch")


def page_investigate():
    real = [d for d in KB.docs.values() if not d["synthetic"]]
    hero("Investigate a question",
         "Finds the evidence, answers only from it with citations, checks every sentence, and separates "
         "facts, conflicts, inferences and missing information.",
         chips=[(len(real), " documents"), (len({d.get("deal_id") for d in real if d.get("deal_id")}), " deals"),
                (2, " regulators · EC & UK CMA"), (len({d["format"] for d in real}), " formats")])

    def pick():
        if st.session_state.get("example"):
            st.session_state["q"] = st.session_state["example"]

    st.pills("Try an example", EXAMPLES, key="example", on_change=pick)
    q = st.text_area("Your question", key="q", height=90, placeholder="e.g. Why did the CMA block Microsoft/Activision?")
    with st.expander("Settings  ·  defaults are the best choice for normal use", icon=":material/tune:"):
        c = st.columns(3)
        strategy = c[0].selectbox("Retrieval strategy", STRATEGIES, index=STRATEGIES.index(config.DEFAULT_STRATEGY),
                                  format_func=lambda s: f"{s} · {STRATEGY_HELP[s]}")
        llm = c[1].selectbox("Answer model", config.LLM_CANDIDATES,
                             index=config.LLM_CANDIDATES.index(config.LLM_MODEL),
                             format_func=lambda m: m.split("/")[-1] + (" · better, ~40 s" if "1.5B" in m else " · faster, ~14 s"))
        multistep = c[2].toggle("multi-step retrieval", True)
        generate = c[2].toggle("generate answer", True)
        synthetic = c[2].toggle("include synthetic test documents", False)
        if synthetic:
            st.warning("Synthetic documents are modified copies with one changed fact. "
                       "Use them only to demonstrate contradiction detection.", icon=":material/science:")
    if st.button("Investigate", type="primary", icon=":material/search:"):
        if not (q or "").strip():
            st.toast("Type a question or pick an example first.", icon=":material/edit:")
        else:
            from src.investigate import investigate
            with st.spinner("Route → retrieve → check conflicts → generate → verify ..."):
                st.session_state["report"] = investigate(KB, q, strategy=strategy, use_multistep=multistep,
                                                         include_synthetic=synthetic, generate=generate, llm_model=llm)
    if st.session_state.get("report"):
        show_report(st.session_state["report"])
    else:
        how_it_works()


HOW = [("🧭", "#dbeafe", "Route", "Fine-tuned BERT reads the question and picks the retrieval plan."),
       ("📚", "#ccfbf1", "Retrieve", "BM25, embeddings and the company graph, fused and reranked; extra rounds fill gaps."),
       ("⚖️", "#ede9fe", "Compare", "Sentences from different documents are checked for real vs explained conflicts."),
       ("✍️", "#fef3c7", "Answer", "Qwen writes an answer only from the evidence, with citations."),
       ("✅", "#dcfce7", "Verify", "NLI checks every sentence; unsupported answers are withheld.")]


def how_it_works():
    show('<div class="side-h" style="color:#64748b">How it works</div><div class="how">' + "".join(
        f'<div class="c"><span class="n">0{i}</span><div class="i" style="background:{bg}">{ic}</div>'
        f'<div class="h">{esc(h)}</div><div class="d">{esc(d)}</div></div>'
        for i, (ic, bg, h, d) in enumerate(HOW, 1)) + "</div>")


# ---------------------------------------------------------------- 2. compare strategies
def page_compare():
    hero("Compare retrieval strategies",
         "The same question through every retriever. Each is strong on one kind of question; the router combines them.")
    q = st.text_input("Question", EXAMPLES[1])
    k = st.slider("Documents per strategy (top-k)", 1, 10, config.TOP_K)
    if st.button("Compare", type="primary", icon=":material/compare_arrows:"):
        rows = []
        for s in STRATEGIES:
            if s == "adaptive_bert" and KB.learned_router is None:
                continue
            t0 = time.time()
            ranked, trace = KB.search(q, s, k=k, return_trace=True)
            ms = (time.time() - t0) * 1000
            docs = list(dict.fromkeys(KB.chunks[c]["doc_id"] for c, _ in ranked))
            rows.append({"strategy": s, "what it is": STRATEGY_HELP[s], "intent": trace.get("intent", "") or "-",
                         "latency (ms)": round(ms), "top documents": "\n".join(docs[:k])})
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch", row_height=110,
                     column_config={"latency (ms)": st.column_config.ProgressColumn(
                         "latency (ms)", format="%d ms", min_value=0, max_value=int(df["latency (ms)"].max()) or 1)})


# ---------------------------------------------------------------- 3. upload
def page_upload():
    hero("Upload an unseen document",
         "JSON, HTML, PDF or TXT. The file is cleaned, checked for duplicates, classified, split into passages and "
         "indexed immediately. It is not saved permanently: a restart returns to the original corpus.")
    st.caption("Hold-out demo files (never indexed): data/raw/… deal H01 Synopsys/Ansys and "
               "D05_EC_STATEMENT-24-521 (Amazon/iRobot abandonment); see data/documents.csv, split = holdout.")
    files = st.file_uploader("Files", type=["json", "html", "htm", "pdf", "txt"], accept_multiple_files=True)
    if files and st.button("Ingest", type="primary", icon=":material/upload:"):
        up_dir = config.DATA / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            dst = up_dir / f.name
            dst.write_bytes(f.getvalue())
            with st.spinner(f"Ingesting {f.name} ..."):
                r = KB.ingest(dst, {"doc_id": "UP_" + dst.stem[:40]})
            d = KB.docs.get(r["doc_id"], {})
            n_rel = sum(len(c["relations"]) for c in KB.chunks.values() if c["doc_id"] == r["doc_id"])
            ents = sorted({e[1] for c in KB.chunks.values() if c["doc_id"] == r["doc_id"]
                           for e in c["entities"] if e[0] == "ORG"})[:12]
            dup = r.get("duplicate", r.get("status"))
            show(f'<div class="card"><div class="h">{pill(str(r["status"]).upper(), "#2563eb")}'
                 f'<span><b>{esc(f.name)}</b></span></div></div>')
            stats([("predicted event", r.get("event") or "-", "document classifier"),
                   ("passages", r.get("chunks") or 0, "chunks indexed"), ("relations", n_rel, "for the graph"),
                   ("duplicate check", dup, f"of {r['duplicate_of']}" if r.get("duplicate_of") else ""),
                   ("time", f"{r.get('seconds')} s", "")])
            show(f'<div class="card"><div class="t">date <b>{esc(d.get("date") or "n.d.")}</b> · source '
                 f'<b>{esc(d.get("source"))}</b> · companies <b>{esc(", ".join(d.get("companies", [])[:8]) or "-")}</b>'
                 f'<br>organisations (spaCy NER): {esc(", ".join(ents) or "-")}</div></div>')
        st.success("Done. Ask about the new document on the Investigate page.", icon=":material/check:")


# ---------------------------------------------------------------- 4. contradiction
def page_contradiction():
    from src.contradiction import compare
    hero("Contradiction check",
         "Two statements can differ without contradicting each other. The checker compares decisions, amounts, "
         "companies, dates and regulators, uses NLI, and explains why they differ.")
    regs = ["UK CMA", "European Commission"]
    a, b = st.columns(2)
    with a, st.container(border=True):
        st.markdown("**Statement A**")
        t1 = st.text_area("Text A", "The CMA has cleared Broadcom's $69 billion purchase of VMware", label_visibility="collapsed")
        s1 = st.selectbox("Regulator A", regs, 0)
        d1 = st.text_input("Date A (YYYY-MM-DD)", "2023-08-21")
    with b, st.container(border=True):
        st.markdown("**Statement B**")
        t2 = st.text_area("Text B", "The approval is conditional upon full compliance with the commitments offered by Broadcom.",
                          label_visibility="collapsed")
        s2 = st.selectbox("Regulator B", regs, 1)
        d2 = st.text_input("Date B (YYYY-MM-DD)", "2023-07-12")
    if st.button("Compare", type="primary", icon=":material/rule:"):
        r = compare({"text": t1, "source": s1, "date": d1}, {"text": t2, "source": s2, "date": d2})
        col = LABEL.get(r["label"], "#64748b")
        show(f'<div class="result" style="background:{col}"><div class="big">{esc(r["label"].upper())}</div>'
             f'<div class="sub">{esc(LABEL_TEXT.get(r["label"], ""))}</div></div>')
        for x in r["reasons"]:
            show(f'<div class="card"><div class="t">• {esc(x)}</div></div>')
        st.progress(min(1.0, float(r["nli_contradiction"])), text=f"NLI P(contradiction) = {r['nli_contradiction']}")
        sig = r["signals"]
        st.dataframe(pd.DataFrame([{"signal": k, "value": str(sig[k])} for k in
                                   ("decision", "money", "companies", "statement_dates", "regulators")]),
                     hide_index=True, width="stretch")


# ---------------------------------------------------------------- 5. verify
def page_verify():
    from src.verifier import verify_claim_with_retrieval
    hero("Verify a claim",
         "Retrieves evidence, picks the most relevant sentences and lets an NLI model decide: supported, refuted, "
         "or not enough information.")
    claim = st.text_area("Claim", "The European Commission approved the Activision Blizzard acquisition subject to "
                                  "commitments offered by Microsoft.")
    if st.button("Verify", type="primary", icon=":material/fact_check:"):
        with st.spinner("Verifying ..."):
            r = verify_claim_with_retrieval(KB, claim)
        col = LABEL.get(r["label"], "#64748b")
        show(f'<div class="result" style="background:{col}"><div class="big">{esc(r["label"].replace("_", " "))}</div>'
             f'<div class="sub">{esc("; ".join(r["reasons"]))}</div></div>')
        stats([("entailment", r["entailment"], "claim follows from evidence"),
               ("contradiction", r["contradiction"], "claim conflicts with evidence"),
               ("retrieval rounds", r["rounds"], "")])
        e = r["evidence"] or {}
        if e:
            show(f'<div class="card"><div class="h">{pill("BEST EVIDENCE", "#0f172a")}{src_tag(e.get("source"))}'
                 f'<span>{esc(e.get("doc_id"))} · {esc(e.get("date") or "n.d.")}</span></div>'
                 f'<div class="quote">“{esc(e.get("sentence"))}”</div></div>')


# ---------------------------------------------------------------- 6. knowledge base
def page_kb():
    hero("Knowledge base", "Every indexed document with its metadata, predicted event type and duplicate status.")
    df = pd.DataFrame([{"doc_id": d["doc_id"], "source": d["source"], "date": d["date"], "format": d["format"],
                        "event (predicted)": d["predicted_event"], "event (gold)": d.get("gold_event"),
                        "duplicate": d["duplicate_status"], "duplicate_of": d["duplicate_of"],
                        "synthetic": d["synthetic"], "words": d["n_words"]} for d in KB.docs.values()])
    c = st.columns(3)
    srcs = c[0].multiselect("Source", sorted(df["source"].unique()))
    fmts = c[1].multiselect("Format", sorted(df["format"].unique()))
    text = c[2].text_input("Search doc_id")
    if srcs:
        df = df[df["source"].isin(srcs)]
    if fmts:
        df = df[df["format"].isin(fmts)]
    if text:
        df = df[df["doc_id"].str.contains(text, case=False)]
    stats([("documents shown", len(df), ""), ("formats", df["format"].nunique(), ", ".join(sorted(df["format"].unique()))),
           ("near-duplicates", int((df["duplicate"] != "new").sum()) if len(df) else 0, "found at ingestion"),
           ("median length", f"{int(df['words'].median()) if len(df) else 0} words", "")])
    st.dataframe(df, hide_index=True, width="stretch", height=460,
                 column_config={"words": st.column_config.ProgressColumn("words", format="%d", min_value=0,
                                                                         max_value=int(df["words"].max()) if len(df) else 1)})
    if len(df):
        st.markdown("**Documents per predicted event type**")
        st.bar_chart(df["event (predicted)"].value_counts(), horizontal=True, color="#2563eb")


PAGES = [st.Page(page_investigate, title="Investigate", icon=":material/search:", default=True),
         st.Page(page_compare, title="Compare strategies", icon=":material/compare_arrows:"),
         st.Page(page_upload, title="Upload document", icon=":material/upload_file:"),
         st.Page(page_contradiction, title="Contradiction check", icon=":material/rule:"),
         st.Page(page_verify, title="Verify a claim", icon=":material/fact_check:"),
         st.Page(page_kb, title="Knowledge base", icon=":material/database:")]
nav = st.navigation(PAGES, position="top")
topbar()
nav.run()
