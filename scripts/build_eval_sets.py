"""Build eval/queries.csv, eval/contradiction_pairs.csv and eval/claims.csv from the fact table.

  python scripts/build_eval_sets.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
EVAL.mkdir(exist_ok=True)

facts = {r["fact_id"]: r for r in csv.DictReader(open(ROOT / "data" / "fact_table.csv", encoding="utf-8"))}

# (qid, query type, query, reference answer, fact ids, needs_holdout)
#   needs_holdout=True -> the full answer is only possible after the hold-out documents are uploaded
Q = [
 # ---- EXACT: exact terminology, numbers, names, references
 ("Q01","exact","What did the European Commission send to Broadcom in April 2023?",
  "The European Commission sent Broadcom a Statement of Objections on 12 April 2023 about its proposed acquisition of VMware.", ["F013"], False),
 ("Q02","exact","What was the purchase price of USD 68.7 billion for?",
  "It is the price Microsoft agreed (January 2022) to pay for Activision Blizzard.", ["F007"], False),
 ("Q03","exact","Which merger case has the CMA reference ME/7011/22?",
  "ME/7011/22 is the CMA case on Broadcom's anticipated acquisition of VMware.", ["F015"], False),
 ("Q04","exact","Which deal had undertakings in lieu of reference accepted on 13 October 2023?",
  "Microsoft's restructured acquisition of Activision Blizzard (excluding Activision's non-EEA cloud streaming rights).", ["F009"], False),
 ("Q05","exact","What penalty did the CMA impose on Meta on 4 February 2022?",
  "A £1.5 million penalty (on Meta Platforms, Tabby Acquisition Sub and Facebook UK) for failing to comply with the CMA's "
  "initial enforcement order of 9 June 2020: Meta did not inform the CMA or seek its consent before key staff left.",
  ["F055"], False),
 ("Q06","exact","Which acquisition did the European Commission approve unconditionally in December 2021?",
  "Microsoft's acquisition of Nuance Communications (approved on 21 December 2021).", ["F041"], False),
 ("Q07","exact","Which regulator said Amazon's partnership with Anthropic does not qualify for investigation?",
  "The UK CMA: on 27 September 2024 it decided that Amazon's partnership with Anthropic does not qualify for investigation "
  "under the merger provisions of the Enterprise Act 2002.", ["F070"], False),
 ("Q08","exact","What does ABK stand for in the CMA's Microsoft decision?",
  "ABK is the CMA's abbreviation for Activision Blizzard, Inc.", ["F007"], False),
 ("Q09","exact","Which documents mention Ubisoft?",
  "Four CMA documents on Microsoft/Activision: the news release 'New Microsoft/Activision deal addresses previous CMA concerns "
  "in cloud gaming' (22 September 2023); the case page of the Microsoft / Activision Blizzard (ex-cloud streaming rights) "
  "merger inquiry; the Summary of Phase 1 decision of that ex-cloud streaming rights inquiry; and the Summary of phase 1 "
  "decision of the original Microsoft / Activision Blizzard merger inquiry (2022).",
  ["F008"], False),
 # ---- SEMANTIC: paraphrased, little keyword overlap
 ("Q10","semantic","Why was the British competition watchdog worried about the video game takeover?",
  "The CMA concluded the deal would harm competition in cloud gaming (Microsoft already had 60-70% of cloud gaming) and blocked it on 26 April 2023; earlier console concerns were dropped in March 2023.", ["F006","F005","F010"], False),
 ("Q11","semantic","Which deals fell apart because the buyer walked away during a review?",
  "NVIDIA/Arm (abandoned 8 February 2022) and Adobe/Figma (abandoned 18 December 2023).", ["F024","F032","F033"], False),
 ("Q12","semantic","Did a regulator force Facebook to undo a purchase it had already completed?",
  "Yes. The CMA ordered Facebook/Meta to sell Giphy (30 November 2021, confirmed again on 18 October 2022); Giphy was sold to Shutterstock on 23 June 2023.", ["F054","F058","F059"], False),
 ("Q13","semantic","Which approvals came with promises the buyer had to keep?",
  "EC conditional clearances: Google/Fitbit (Dec 2020), Meta/Kustomer (Jan 2022), Microsoft/Activision (May 2023), Broadcom/VMware (Jul 2023); and the CMA's October 2023 approval of the restructured Microsoft/Activision deal.", ["F046","F049","F002","F014","F009"], False),
 ("Q14","semantic","Was the chip designer takeover by the graphics card company ever completed?",
  "No. NVIDIA abandoned its acquisition of Arm on 8 February 2022, during the CMA's in-depth investigation.", ["F024"], False),
 ("Q15","semantic","What was Europe's worry about the robot vacuum cleaner deal?",
  "The European Commission was concerned that Amazon could restrict competition in the market for robot vacuum cleaners "
  "by hampering rival suppliers, for example by delisting rival robot vacuums or reducing their visibility on Amazon's "
  "online marketplace. When it opened its investigation it was also concerned that the deal would strengthen Amazon's "
  "position as an online marketplace provider.",
  ["F037","F038"], False),
 ("Q16","semantic","Which artificial intelligence partnerships did the UK authority look at?",
  "Microsoft/Inflection (cleared 4 September 2024), Amazon/Anthropic (did not qualify, 27 September 2024) and Microsoft/OpenAI (did not qualify, 5 March 2025).", ["F068","F070","F074"], False),
 ("Q17","semantic","Did the design software merger raise problems in Britain?",
  "Yes. On 28 November 2023 the CMA provisionally found that Adobe buying Figma would harm competition and innovation in UK digital design.", ["F030"], False),
 ("Q18","semantic","What happened to the GIF platform in the end?",
  "Giphy was sold by Meta to Shutterstock; the sale completed on 23 June 2023.", ["F059"], False),
 # ---- TEMPORAL
 ("Q19","temporal","When did the European Commission open its in-depth investigation into Microsoft/Activision?",
  "On 8 November 2022.", ["F001"], False),
 ("Q20","temporal","What changed in the CMA's position on Microsoft/Activision between April and October 2023?",
  "The CMA changed from blocking the deal to approving it. On 26 April 2023 it blocked Microsoft's original purchase of "
  "Activision. Microsoft then restructured the deal so that Activision's cloud streaming rights outside the EEA were sold "
  "to Ubisoft, and on 13 October 2023 the CMA approved the restructured deal: it accepted Microsoft's undertakings and "
  "granted consent for the acquisition.",
  ["F006","F008","F009"], False),
 ("Q21","temporal","How long after opening its in-depth probe did the EC clear Broadcom/VMware?",
  "About seven months: opened 20 December 2022, cleared with conditions 12 July 2023.", ["F012","F014"], False),
 ("Q22","temporal","Which regulator decided first on Microsoft/Nuance, the EC or the CMA?",
  "The EC (approved 21 December 2021) decided before the CMA (cleared 2 March 2022).", ["F041","F043"], False),
 ("Q23","temporal","What happened to Meta's Kustomer commitments after the 2022 approval?",
  "The EC approved Meta/Kustomer with commitments on 27 January 2022 and waived those commitments on 13 November 2023.", ["F049","F050"], False),
 ("Q24","temporal","In which year did the CMA clear Amazon's acquisition of iRobot?",
  "2023 (16 June 2023).", ["F035"], False),
 ("Q25","temporal","What happened in the Adobe/Figma case in December 2023?",
  "Adobe and Figma abandoned the deal; the EC took note on 18 December 2023 and the CMA cancelled its inquiry on 18 December 2023.", ["F032","F033"], False),
 ("Q26","temporal","When did the CMA refer Broadcom/VMware to phase 2, and when did it finally clear it?",
  "Referred on 29 March 2023; cleared on 21 August 2023.", ["F015","F017"], False),
 ("Q27","temporal","When did Facebook complete its acquisition of Giphy?",
  "On 15 May 2020.", ["F051"], False),
 # ---- RELATIONSHIP
 ("Q28","relationship","Which companies has Microsoft acquired or partnered with in this collection?",
  "Activision Blizzard, Nuance, Inflection (hiring of former staff / assets) and OpenAI (partnership).", ["F002","F041","F068","F074"], False),
 ("Q29","relationship","Who acquired Mellanox?",
  "NVIDIA (cleared by the European Commission in December 2019).", ["F066"], False),
 ("Q30","relationship","Which companies did NVIDIA try to buy?",
  "Mellanox (cleared by the EC, December 2019) and Arm (abandoned, February 2022).", ["F066","F024"], False),
 ("Q31","relationship","Which companies did Meta (Facebook) acquire according to the documents?",
  "Kustomer and Giphy.", ["F049","F051"], False),
 ("Q32","relationship","Who bought Giphy from Meta?",
  "Shutterstock (completed 23 June 2023).", ["F059"], False),
 ("Q33","relationship","Which company tried to buy iRobot?",
  "Amazon.", ["F035","F037"], False),
 ("Q34","relationship","Who acquired Activision?",
  "The name is ambiguous. (1) In April 2008 the EC approved Vivendi's acquisition of Activision Inc. (2) In 2023 "
  "Microsoft acquired Activision Blizzard, which the EC and CMA documents also call \"Activision\": the EC approved it "
  "with conditions in May 2023, and the CMA approved the restructured deal in October 2023.",
  ["F011","F002","F009"], False),
 ("Q35","relationship","Which regulators reviewed Broadcom's purchase of VMware and what did each decide?",
  "Two regulators. The European Commission cleared it with conditions on 12 July 2023: its in-depth investigation found "
  "the deal would harm competition for Fibre Channel Host-Bus Adapters (FC HBAs), so Broadcom committed to give rivals "
  "such as Marvell access to interoperability information and to the source code of its FC HBA drivers. The UK CMA "
  "cleared it on 21 August 2023 after an in-depth Phase 2 investigation, finding that the deal would not substantially "
  "reduce competition in the supply of server hardware components in the UK.",
  ["F014","F017"], False),
 # ---- MULTI-HOP (needs evidence from several documents)
 ("Q36","multi_hop","Which regulator blocked the takeover of the company that makes Call of Duty, and was that decision later changed?",
  "The UK CMA (Call of Duty is made by Activision, which Microsoft wanted to buy) blocked Microsoft's takeover on "
  "26 April 2023. Yes, the decision was later changed: after Microsoft restructured the deal so that Activision's cloud "
  "streaming rights outside the EEA were sold to Ubisoft, the CMA approved the restructured deal on 13 October 2023.",
  ["F006","F009","F002"], False),
 ("Q37","multi_hop","The company that bought Mellanox later tried to buy which chip designer, and what happened?",
  "NVIDIA bought Mellanox (EC clearance 2019) and later tried to buy Arm, but abandoned the deal on 8 February 2022.", ["F066","F024"], False),
 ("Q38","multi_hop","Did the EU and UK regulators approve Microsoft's acquisition of Activision on the same terms?",
  "No. The EC approved it on 15 May 2023 with commitments; the CMA blocked it on 26 April 2023 and only approved a restructured deal (cloud rights sold to Ubisoft) on 13 October 2023.", ["F002","F006","F009"], False),
 ("Q39","multi_hop","For the deal the CMA cleared after a phase 2 investigation in August 2023, what did the European Commission decide?",
  "That deal is Broadcom/VMware (cleared by the CMA on 21 August 2023 after Phase 2). The European Commission cleared it "
  "with conditions on 12 July 2023: its in-depth investigation found the deal would harm competition for Fibre Channel "
  "Host-Bus Adapters (FC HBAs), so Broadcom committed to give rivals such as Marvell access to interoperability "
  "information and to the source code of its FC HBA drivers.",
  ["F017","F014"], False),
 ("Q40","multi_hop","Which buyer of Nuance also had an AI partnership examined by the CMA, and what was the outcome?",
  "Microsoft; the CMA decided on 5 March 2025 that its partnership with OpenAI does not qualify for investigation (and cleared the Inflection arrangement on 4 September 2024).", ["F041","F074","F068"], False),
 ("Q41","multi_hop","The CMA ordered Facebook to sell Giphy; how did regulators treat Facebook's purchase of Kustomer?",
  "The CMA cleared Facebook/Kustomer on 27 September 2021 and the EC cleared it with commitments on 27 January 2022 (commitments waived on 13 November 2023).", ["F054","F048","F049","F050"], False),
 ("Q42","multi_hop","How much more did Microsoft agree to pay for Activision than for Nuance?",
  "About USD 49 billion more: USD 68.7 billion for Activision versus about USD 19.7 billion for Nuance.", ["F007","F044"], False),
 ("Q43","multi_hop","Which deals did the EC and the CMA treat differently?",
  "Microsoft/Activision (EC conditional approval vs CMA block, later restructured approval); Broadcom/VMware (EC conditional vs CMA unconditional); Amazon/iRobot (CMA cleared vs EC Statement of Objections).", ["F002","F006","F014","F017","F035","F038"], False),
 # ---- CONTRADICTION (conflicting-looking evidence)
 ("Q44","contradiction","Was the Broadcom/VMware deal worth $61 billion or $69 billion?",
  "Both figures are correct: $61 billion of equity plus $8 billion of assumed debt = $69 billion. This is a scope difference, not a contradiction.", ["F018"], False),
 ("Q45","contradiction","Did regulators approve or block Microsoft's purchase of Activision?",
  "Both, for different regulators and dates: the CMA blocked it (26 April 2023) and later cleared a restructured deal (13 October 2023); the EC approved it with conditions (15 May 2023).", ["F002","F006","F009"], False),
 ("Q46","contradiction","Is the iRobot deal value $1.7 billion or €1.56 billion?",
  "Same deal, different currencies: the CMA states $1.7 billion, the EC (hold-out statement) about €1.56 billion. Terminology difference, not a contradiction. Before the upload only $1.7 billion is supported.", ["F036","F040"], True),
 ("Q47","contradiction","Did the CMA fine Meta £50.5 million or £1.5 million?",
  "Both: £50.5 million for breaching the initial enforcement order, and a separate £1.5 million penalty on 4 February 2022 for key staff departure breaches. Scope difference (two different penalties).", ["F055","F056"], False),
 ("Q48","contradiction","Did the CMA find concerns about consoles in Microsoft/Activision?",
  "Provisionally yes (8 February 2023), but the 24 March 2023 addendum dropped the console concerns; the final block (26 April 2023) was about cloud gaming. Reporting-period difference.", ["F004","F005","F006"], False),
 ("Q49","contradiction","Was it Facebook or Meta that was ordered to sell Giphy?",
  "The same company: Facebook renamed itself Meta in October 2021. It was ordered to sell Giphy on 30 November 2021 and again after the remittal on 18 October 2022. Terminology and period difference.", ["F054","F058"], False),
 ("Q50","contradiction","Did the Commission approve Meta's purchase of Kustomer with or without conditions?",
  "With conditions (27 January 2022); the conditions were later waived (13 November 2023). Reporting-period difference.", ["F049","F050"], False),
 # ---- UNANSWERABLE (system must abstain / report missing information)
 ("Q51","unanswerable","What did China's SAMR decide about Broadcom/VMware?",
  "NOT IN CORPUS: the collection contains only EC and CMA documents.", [], False),
 ("Q52","unanswerable","What fine did the US FTC impose on Microsoft over Activision?",
  "NOT IN CORPUS: no FTC documents are included.", [], False),
 ("Q53","unanswerable","Who is the chief executive of Figma?",
  "NOT IN CORPUS.", [], False),
 ("Q54","unanswerable","What was Amazon's share price after the iRobot decision?",
  "NOT IN CORPUS.", [], False),
 ("Q55","unanswerable","What did the CMA decide about Google's acquisition of Fitbit?",
  "NOT IN CORPUS: only European Commission documents cover Google/Fitbit.", [], False),
 ("Q56","unanswerable","What is the outcome of the Synopsys/Ansys merger review?",
  "Before upload: NOT IN CORPUS. After uploading the hold-out documents: EC cleared it with conditions (10 January 2025) and the CMA accepted undertakings in lieu (5 March 2025).", ["F078","F079"], True),
 ("Q57","unanswerable","How much did Microsoft pay for Inflection?",
  "NOT IN CORPUS: no payment amount is stated.", [], False),
 ("Q58","unanswerable","Did Amazon complete its acquisition of iRobot?",
  "Before upload: not stated (last corpus event is the EC Statement of Objections, 27 November 2023). After uploading the hold-out EC statement: no, Amazon and iRobot abandoned the deal (29 January 2024).", ["F039"], True),
]

# ---- contradiction gold pairs: (pair id, fact A, fact B, label, explanation)
REAL_PAIRS = [
 ("R01","F002","F006","entity","EC approved vs CMA blocked: different regulators"),
 ("R02","F006","F009","period","CMA blocked in April 2023, cleared a restructured deal in October 2023"),
 ("R03","F018","F017","scope","$69bn includes $8bn assumed debt; USD 61bn is equity only"),
 ("R04","F036","F040","terminology","same price in two currencies (USD vs EUR)"),
 ("R05","F055","F056","scope","two different penalties for two different breaches"),
 ("R06","F035","F038","entity","CMA cleared vs EC Statement of Objections: different regulators"),
 ("R07","F011","F002","period","Vivendi (2008) and Microsoft (2023) acquisitions of Activision: different deals and years"),
 ("R08","F049","F050","period","commitments imposed in 2022 and waived in 2023"),
 ("R09","F004","F005","period","console concern provisionally found, then dropped a month later"),
 ("R10","F054","F058","terminology","Facebook and Meta are the same company (renamed October 2021)"),
 ("R11","F014","F017","entity","EC conditional clearance vs CMA unconditional clearance"),
 ("R12","F041","F043","consistent","EC and CMA both cleared Microsoft/Nuance"),
 ("R13","F016","F017","consistent","provisional clearance followed by final clearance"),
 ("R14","F012","F014","consistent","investigation opened, later cleared: normal progression"),
 ("R15","F052","F054","consistent","concerns found, later divestment ordered: normal progression"),
 ("R16","F024","F023","consistent","referral to phase 2, then abandonment"),
]

# ---- claims for the verifier: (claim id, claim, gold label, fact id)
CLAIMS = [
 # SUPPORTED
 ("C01","The European Commission opened an in-depth investigation into Microsoft's acquisition of Activision Blizzard.","SUPPORTED","F001"),
 ("C02","The CMA blocked Microsoft's proposed purchase of Activision in April 2023.","SUPPORTED","F006"),
 ("C03","The European Commission approved the Activision Blizzard acquisition subject to commitments offered by Microsoft.","SUPPORTED","F002"),
 ("C04","The CMA cleared Broadcom's purchase of VMware after an in-depth Phase 2 investigation.","SUPPORTED","F017"),
 ("C05","The European Commission sent Broadcom a Statement of Objections about the VMware acquisition.","SUPPORTED","F013"),
 ("C06","NVIDIA abandoned its proposed acquisition of Arm.","SUPPORTED","F024"),
 ("C07","Adobe and Figma decided to terminate their merger agreement.","SUPPORTED","F032"),
 ("C08","The CMA cleared Amazon's acquisition of iRobot.","SUPPORTED","F035"),
 ("C09","The European Commission approved Microsoft's acquisition of Nuance without conditions.","SUPPORTED","F041"),
 ("C10","The approval of Google's acquisition of Fitbit was conditional on commitments.","SUPPORTED","F046"),
 ("C11","The CMA required Facebook to sell Giphy.","SUPPORTED","F054"),
 ("C12","Giphy was sold to Shutterstock.","SUPPORTED","F059"),
 ("C13","The CMA imposed a penalty of £1.5 million on Meta.","SUPPORTED","F055"),
 ("C14","The CMA decided that Amazon's partnership with Anthropic does not qualify for investigation.","SUPPORTED","F070"),
 ("C15","The CMA cleared Microsoft's hiring of former Inflection employees.","SUPPORTED","F068"),
 ("C16","The Broadcom and VMware deal is valued at $69 billion.","SUPPORTED","F018"),
 ("C17","Amazon agreed to acquire iRobot for $1.7 billion.","SUPPORTED","F036"),
 ("C18","The European Commission cleared the acquisition of Xilinx by AMD.","SUPPORTED","F062"),
 ("C19","The European Commission waived the commitments made by Meta for its acquisition of Kustomer.","SUPPORTED","F050"),
 ("C20","The CMA referred Adobe's acquisition of Figma for an in-depth investigation.","SUPPORTED","F027"),
 # REFUTED (one element changed)
 ("C21","The CMA cleared Microsoft's original acquisition of Activision in April 2023.","REFUTED","F006"),
 ("C22","The European Commission approved the Activision Blizzard acquisition unconditionally.","REFUTED","F002"),
 ("C23","The CMA blocked Broadcom's purchase of VMware.","REFUTED","F017"),
 ("C24","NVIDIA completed its acquisition of Arm.","REFUTED","F024"),
 ("C25","The European Commission cleared Adobe's acquisition of Figma.","REFUTED","F032"),
 ("C26","The CMA blocked Amazon's acquisition of iRobot.","REFUTED","F035"),
 ("C27","The European Commission prohibited Microsoft's acquisition of Nuance.","REFUTED","F041"),
 ("C28","Google's acquisition of Fitbit was approved without any commitments.","REFUTED","F046"),
 ("C29","The CMA allowed Facebook to keep Giphy.","REFUTED","F054"),
 ("C30","Giphy was sold to Getty Images.","REFUTED","F059"),
 ("C31","The CMA imposed a penalty of £15 million on Meta on 4 February 2022.","REFUTED","F055"),
 ("C32","The CMA opened a full phase 2 investigation into Amazon's partnership with Anthropic.","REFUTED","F070"),
 ("C33","The Broadcom and VMware deal is valued at $95 billion.","REFUTED","F018"),
 ("C34","Amazon agreed to acquire iRobot for $3 billion.","REFUTED","F036"),
 ("C35","The CMA blocked Microsoft's acquisition of Nuance.","REFUTED","F043"),
 ("C36","The European Commission opened its Activision investigation in 2021.","REFUTED","F001"),
 ("C37","Facebook acquired Giphy in 2022.","REFUTED","F051"),
 ("C38","The CMA cleared the acquisition of Juniper Networks by Cisco.","REFUTED","F065"),
 ("C39","Microsoft agreed to pay USD 90 billion for Activision Blizzard.","REFUTED","F007"),
 ("C40","The CMA cancelled its NVIDIA/Arm inquiry because it cleared the deal.","REFUTED","F024"),
 # NOT ENOUGH INFO (plausible but not stated anywhere in the corpus)
 ("C41","The US FTC sued to block Microsoft's acquisition of Activision.","NOT_ENOUGH_INFO",""),
 ("C42","China's SAMR approved Broadcom's acquisition of VMware.","NOT_ENOUGH_INFO",""),
 ("C43","Microsoft paid $650 million to Inflection.","NOT_ENOUGH_INFO",""),
 ("C44","The CMA reviewed Google's acquisition of Fitbit.","NOT_ENOUGH_INFO",""),
 ("C45","Figma's chief executive opposed the regulators' decisions.","NOT_ENOUGH_INFO",""),
 ("C46","Amazon's share price fell after the iRobot investigation.","NOT_ENOUGH_INFO",""),
 ("C47","The Japanese competition authority cleared NVIDIA's acquisition of Mellanox.","NOT_ENOUGH_INFO",""),
 ("C48","Microsoft plans to acquire OpenAI outright in 2026.","NOT_ENOUGH_INFO",""),
 ("C49","HPE paid $14 billion for Juniper Networks.","NOT_ENOUGH_INFO",""),
 ("C50","Adobe paid Figma a termination fee of $1 billion.","NOT_ENOUGH_INFO",""),
 ("C51","Sony appealed the European Commission's Activision decision.","NOT_ENOUGH_INFO",""),
 ("C52","The CMA fined Broadcom for gun-jumping.","NOT_ENOUGH_INFO",""),
 ("C53","Meta appealed the CMA's Kustomer decision.","NOT_ENOUGH_INFO",""),
 ("C54","Anthropic's annual revenue exceeded $1 billion in 2024.","NOT_ENOUGH_INFO",""),
 ("C55","AMD closed the Xilinx acquisition in February 2022.","NOT_ENOUGH_INFO",""),
 ("C56","Shutterstock paid $53 million for Giphy.","NOT_ENOUGH_INFO",""),
 ("C57","The European Commission investigated Microsoft's partnership with OpenAI under merger rules.","NOT_ENOUGH_INFO",""),
 ("C58","NVIDIA paid $6.9 billion for Mellanox.","NOT_ENOUGH_INFO",""),
 ("C59","The Competition Appeal Tribunal overturned the CMA's Broadcom decision.","NOT_ENOUGH_INFO",""),
 ("C60","Google sold Fitbit's health data business after the merger.","NOT_ENOUGH_INFO",""),
]


# extra relevant documents per query
EXTRA_DOCS = {
    "Q09": ["D01_CMA_PDF_MS_A_phase_1_decision_summary_Publicatio",
            "D01_CMA_PDF_Microsoft_Activision_Summary_phase_1_dec"],
}


def gold_docs(fact_ids):
    docs = []
    for fid in fact_ids:
        f = facts[fid]
        for d in (f["evidence_doc"], f["second_doc"]):
            if d and d not in docs:
                docs.append(d)
    return docs


def main():
    # keep the checked_by names when regenerating
    old = EVAL / "queries.csv"
    checked = ({r["qid"]: r.get("checked_by", "") for r in csv.DictReader(open(old, encoding="utf-8-sig"))}
               if old.exists() else {})
    with open(EVAL / "queries.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "query_type", "query", "reference_answer", "fact_ids", "relevant_docs",
                    "all_facts_two_source", "needs_holdout", "checked_by"])
        for qid, qt, q, a, fids, hold in Q:
            two = all(facts[f]["two_source"] == "True" for f in fids) if fids else ""
            docs = gold_docs(fids) + [d for d in EXTRA_DOCS.get(qid, []) if d not in gold_docs(fids)]
            w.writerow([qid, qt, q, a, ";".join(fids), ";".join(docs), two, hold, checked.get(qid, "")])

    syn = [r for r in csv.DictReader(open(ROOT / "data" / "documents.csv", encoding="utf-8")) if r["split"] == "synthetic"]
    with open(EVAL / "contradiction_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "doc_a", "text_a", "doc_b", "text_b", "label", "explanation", "synthetic"])
        for r in syn:   # genuine contradictions: original passage vs. one-fact-changed copy
            note = dict(kv.split("=", 1) for kv in r["note"].split("; ") if "=" in kv)
            orig = note["original"].strip("'"); new = note["new"].strip("'")
            w.writerow([r["doc_id"][:3], note["base"], orig, r["doc_id"], new, "genuine",
                        f"synthetic: {note['change']} changed", True])
        for pid, fa, fb, label, expl in REAL_PAIRS:
            A, B = facts[fa], facts[fb]
            w.writerow([pid, A["evidence_doc"], A["evidence_quote"], B["evidence_doc"], B["evidence_quote"],
                        label, expl, False])

    with open(EVAL / "claims.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["claim_id", "claim", "label", "fact_id"])
        w.writerows(CLAIMS)

    from collections import Counter
    print("queries:", len(Q), Counter(q[1] for q in Q))
    print("contradiction pairs:", len(syn) + len(REAL_PAIRS), "(", len(syn), "genuine synthetic +", len(REAL_PAIRS), "real )")
    print("claims:", len(CLAIMS), Counter(c[2] for c in CLAIMS))


if __name__ == "__main__":
    main()
