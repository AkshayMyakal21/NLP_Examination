"""Build data/fact_table.csv (one row per regulatory event) and check that every quote appears in its document.

  python scripts/build_fact_table.py
"""
import csv, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.loaders import load_document  # noqa: E402

# event vocabulary
#   opened, concerns, referred_phase2, provisional_concerns, provisionally_cleared, cleared,
#   cleared_conditions, blocked, divestment_ordered, abandoned, cancelled, not_qualifying,
#   penalty, value, other
F = [
 # ---------------- D01 Microsoft / Activision Blizzard
 ("F001","D01","EC","opened","2022-11-08","", "D01_EC_IP-22-6578","has opened an in-depth investigation to assess the proposed acquisition of Activision Blizzard by Microsoft",
  "D01_EC_MEX-22-6729","has opened an in-depth investigation to assess the proposed acquisition of Activision Blizzard by Microsoft"),
 ("F002","D01","EC","cleared_conditions","2023-05-15","", "D01_EC_IP-23-2705","The approval is conditional on full compliance with the commitments offered by Microsoft.",
  "D01_EC_MEX-23-2784","The approval is conditional on full compliance with the commitments offered by Microsoft, which fully address"),
 ("F003","D01","CMA","referred_phase2","2022-09-15","", "D01_CMA_PDF_Decision_to_refer","The CMA's decision to refer under section 33 of the Enterprise Act 2002 given on 15 September 2022",
  "D01_CMA_PDF_Microsoft_Activision_Summary_phase","meets the threshold for reference to an in-depth phase 2 investigation"),
 ("F004","D01","CMA","provisional_concerns","2023-02-08","", "D01_CMA_CASE_microsoft-slash-activision-blizzard-merg","8 February 2023: The CMA has provisionally found competition concerns",
  "D01_CMA_NEWS_microsoft-activision-deal-could-harm","A CMA investigation has provisionally concluded that Microsoft's proposed acquisition of Activision could result in higher prices"),
 ("F005","D01","CMA","other","2023-03-24","console concerns dropped", "D01_CMA_NEWS_cma-narrows","New evidence provisionally alleviates concerns in relation to supply of gaming consoles in the UK",
  "D01_CMA_CASE_microsoft-slash-activision-blizzard-merg","24 March 2023: The provisional findings addendum outlines the Group's revisions to the provisional SLC finding"),
 ("F006","D01","CMA","blocked","2023-04-26","", "D01_CMA_NEWS_microsoft-activision-deal-prevented","The CMA has prevented Microsoft's proposed purchase of Activision",
  "D01_CMA_CASE_microsoft-slash-activision-blizzard-merg","26 April 2023: The CMA has published its final report."),
 ("F007","D01","CMA","value","2022-01","USD 68.7 billion", "D01_CMA_PDF_Microsoft_Activision_Summary_phase","agreed to acquire ABK for a purchase price of USD 68.7 billion",
  "D01_CMA_NEWS_microsoft-activision-deal-could-harm","Microsoft entered into a $68.7 billion deal to buy Activision"),
 ("F008","D01","CMA","other","2023-09-22","restructured deal: cloud rights sold to Ubisoft", "D01_CMA_NEWS_new-microsoft-activision","The sale of Activision's cloud gaming rights to Ubisoft substantially addresses previous concerns",
  "D01_CMA_CASE_microsoft-slash-activision-blizzard-ex-c","22 September 2023: The CMA is consulting on proposed undertakings in lieu of a reference"),
 ("F009","D01","CMA","cleared_conditions","2023-10-13","restructured deal (excluding non-EEA cloud streaming rights)", "D01_CMA_CASE_microsoft-slash-activision-blizzard-ex-c","13 October 2023: The CMA has decided to grant consent for Microsoft Corporation to acquire Activision Blizzard",
  "D01_CMA_CASE_microsoft-slash-activision-blizzard-merg","13 October 2023: The CMA decided to grant consent under paragraph 12"),
 ("F010","D01","CMA","other","2023-04-26","Microsoft cloud gaming share 60-70%", "D01_CMA_PDF_Microsoft_Activision_Overview","with a current market share of 60-70%", "", ""),
 # ---------------- X01 distractor: Vivendi / Activision (2008)
 ("F011","X01","EC","cleared","2008-04-16","Vivendi acquired Activision", "D01_EC_IP-08-590","Commission approves proposed acquisition of Activision by Vivendi", "", ""),
 # ---------------- D02 Broadcom / VMware
 ("F012","D02","EC","opened","2022-12-20","", "D02_EC_IP-22-7835","has opened an in-depth investigation to assess, under the EU Merger Regulation, the proposed acquisition of VMware by Broadcom",
  "D02_EC_MEX-22-7867","has opened an in-depth investigation to assess, under the EU Merger Regulation, the proposed acquisition of VMware by Broadcom"),
 ("F013","D02","EC","concerns","2023-04-12","Statement of Objections", "D02_EC_IP-23-2146","The European Commission has informed Broadcom of its preliminary view",
  "D02_EC_MEX-23-2222","The European Commission has informed Broadcom of its preliminary view"),
 ("F014","D02","EC","cleared_conditions","2023-07-12","", "D02_EC_IP-23-3777","The approval is conditional upon full compliance with the commitments offered by Broadcom.",
  "D02_EC_MEX-23-3824","The approval is conditional upon full compliance with the commitments offered by Broadcom."),
 ("F015","D02","CMA","referred_phase2","2023-03-29","", "D02_CMA_CASE","29 March 2023: The CMA has referred the anticipated acquisition by Broadcom Inc. of VMware, Inc. for an in-depth investigation.",
  "D02_CMA_PDF_A_Broadcom_VMware_Decision_to_refer","The CMA's decision to refer under section 33 of the Enterprise Act 2002 given on 29 March 2023"),
 ("F016","D02","CMA","provisionally_cleared","2023-07-19","", "D02_CMA_CASE","19 July 2023: The CMA has provisionally cleared the anticipated acquisition by Broadcom Inc. of VMware, Inc.",
  "D02_CMA_PDF_Summary_of_provisional","Notified: 19 July 2023"),
 ("F017","D02","CMA","cleared","2023-08-21","", "D02_CMA_NEWS_cma-clears","The CMA has cleared Broadcom's $69 billion purchase of VMware following an in-depth Phase 2 investigation.",
  "D02_CMA_PDF_Summary_of_final","may not be expected to result in a substantial lessening of competition"),
 ("F018","D02","CMA","value","2022-05","$69 billion total = $61 billion equity + $8 billion debt", "D02_CMA_NEWS_cma-clears","The Broadcom / VMware deal is valued at $69 billion, consisting of $61 billion of equity and the assumption of $8 billion of debt",
  "D02_CMA_PDF_Summary_of_final","for a purchase price of approximately USD61 billion"),
 # ---------------- D03 NVIDIA / Arm
 ("F019","D03","CMA","opened","2021-01-06","invitation to comment", "D03_CMA_NEWS_cma-to-investigate","The CMA is inviting interested third parties to provide initial views on the anticipated acquisition of Arm by NVIDIA",
  "D03_CMA_CASE","6 January 2021: the Competition and Markets Authority (CMA) is considering whether"),
 ("F020","D03","CMA","value","2020","$40 billion", "D03_CMA_NEWS_cma-to-investigate","in a deal worth $40 billion", "", ""),
 ("F021","D03","CMA","concerns","2021-07-20","report to Secretary of State", "D03_CMA_CASE","20 July 2021: The CMA has delivered its report to the Secretary of State",
  "D03_CMA_NEWS_cma-finds","has found that NVIDIA's purchase of Arm raises serious competition concerns"),
 ("F022","D03","EC","opened","2021-10-27","", "D03_EC_IP-21-5624","The European Commission has opened an in-depth investigation to assess the proposed acquisition of Arm by NVIDIA", "", ""),
 ("F023","D03","CMA","referred_phase2","2021-11-16","referred by the Secretary of State (competition and national security)", "D03_CMA_CASE","16 November 2021: The Secretary of State for Digital, Culture, Media and Sport (DCMS) has referred NVIDIA's proposed acquisition of Arm to the CMA for a phase 2 in-depth investigation",
  "D03_CMA_NEWS_nvidia-abandons","during the CMA's in-depth investigation"),
 ("F024","D03","CMA","abandoned","2022-02-08","", "D03_CMA_NEWS_nvidia-abandons","NVIDIA has abandoned its proposed deal with Arm during the CMA's in-depth investigation",
  "D03_CMA_CASE","8 February 2022: The CMA has cancelled its merger inquiry into the anticipated acquisition by NVIDIA Corporation of Arm Limited."),
 # ---------------- D04 Adobe / Figma
 ("F025","D04","EC","opened","2023-02-15","Article 22 referral accepted", "D04_EC_MEX-23-904","The European Commission has accepted requests submitted by Austria", "", ""),
 ("F026","D04","CMA","opened","2023-05-03","", "D04_CMA_CASE","3 May 2023: The CMA announced the launch of its merger inquiry by notice to the parties.",
  "D04_CMA_PDF_Notice","the anticipated acquisition by Adobe of Figma"),
 ("F027","D04","CMA","referred_phase2","2023-07-13","", "D04_CMA_CASE","13 July 2023: The CMA has referred the anticipated acquisition by Adobe Inc. of Figma, Inc. for an in-depth investigation.",
  "D04_CMA_PDF_Adobe_Figma_Summary","the CMA believes that the Merger meets the threshold for refe"),
 ("F028","D04","EC","opened","2023-08-07","", "D04_EC_IP-23-4082","has opened an in-depth investigation to assess, under the EU Merger Regulation, the proposed acquisition of Figma by Adobe",
  "D04_EC_MEX-23-4104","has opened an in-depth investigation to assess, under the EU Merger Regulation, the proposed acquisition of Figma by Adobe"),
 ("F029","D04","EC","concerns","2023-11-17","Statement of Objections", "D04_EC_IP-23-5778","The European Commission has informed Adobe of its preliminary view",
  "D04_EC_MEX-23-5905","The European Commission has informed Adobe of its preliminary view"),
 ("F030","D04","CMA","provisional_concerns","2023-11-28","", "D04_CMA_NEWS","CMA provisionally finds Adobe's deal to buy Figma would likely harm innovation",
  "D04_CMA_PDF_Summary_of_provisional","Notified: 28 November 2023"),
 ("F031","D04","CMA","value","2022","$20bn", "D04_CMA_NEWS","the $20bn deal would", "", ""),
 ("F032","D04","EC","abandoned","2023-12-18","", "D04_EC_STATEMENT-23-6715","The Commission takes note of Adobe's and Figma's decision to terminate their agreement",
  "D04_EC_MEX-23-6746","The Commission took note of Adobe's and Figma's decision to terminate their agreement"),
 ("F033","D04","CMA","cancelled","2023-12-18","", "D04_CMA_CASE","18 December 2023: The CMA has cancelled its merger inquiry into the anticipated acquisition by Adobe Inc. of Figma, Inc.",
  "D04_EC_STATEMENT-23-6715","decision to terminate their agreement"),
 # ---------------- D05 Amazon / iRobot
 ("F034","D05","CMA","opened","2023-04-18","", "D05_CMA_CASE","18 April 2023: The CMA announced the launch of its merger inquiry by notice to the parties.",
  "D05_CMA_PDF_Notice","18 April 2023"),
 ("F035","D05","CMA","cleared","2023-06-16","", "D05_CMA_CASE","16 June 2023: The CMA has cleared the anticipated acquisition by Amazon.com, Inc of iRobot Corporation.",
  "D05_CMA_PDF_Summary","Following a phase 1 investigation, the Competition and Markets Authority (CMA) does not believe"),
 ("F036","D05","CMA","value","2022-08-04","$1.7 billion", "D05_CMA_PDF_Summary","agreed to acquire iRobot Corporation (iRobot) for $1.7 billion on 4 August 2022", "", ""),
 ("F037","D05","EC","opened","2023-07-06","", "D05_EC_IP-23-3702","has opened an in-depth investigation to assess, under the EU Merger Regulation, the proposed acquisition of iRobot by Amazon",
  "D05_EC_MEX-23-3750","has opened an in-depth investigation to assess, under the EU Merger Regulation, the proposed acquisition of iRobot by Amazon"),
 ("F038","D05","EC","concerns","2023-11-27","Statement of Objections", "D05_EC_IP-23-5990","The European Commission has informed Amazon of its preliminary view",
  "D05_EC_MEX-23-6141","The European Commission has informed Amazon of its preliminary view"),
 ("F039","D05","EC","abandoned","2024-01-29","HOLD-OUT documents", "D05_EC_STATEMENT-24-521","The Commission takes note of Amazon's and iRobot's decision to terminate their agreement",
  "D05_EC_MEX-24-567","The Commission takes note of Amazon's and iRobot's decision to terminate their agreement"),
 ("F040","D05","EC","value","2022","approximately EUR 1.56 billion", "D05_EC_STATEMENT-24-521","it wanted to buy iRobot for approximately €1.56 billion", "", ""),
 # ---------------- D06 Microsoft / Nuance
 ("F041","D06","EC","cleared","2021-12-21","", "D06_EC_IP-21-7067","The European Commission has approved unconditionally, under the EU Merger Regulation, the proposed acquisition of Nuance Communications",
  "D06_EC_MEX-21-7083","The European Commission has approved unconditionally, under the EU Merger Regulation, the proposed acquisition of Nuance Communications"),
 ("F042","D06","CMA","opened","2022-01-12","", "D06_CMA_CASE","12 January 2022: The CMA announced the launch of its merger inquiry by notice to the parties.",
  "D06_CMA_PDF_110122","12 January 2022"),
 ("F043","D06","CMA","cleared","2022-03-02","", "D06_CMA_CASE","2 March 2022: The CMA has cleared the anticipated acquisition by Microsoft Corporate of Nuance Communications, Inc.",
  "D06_CMA_PDF_Microsoft_Nuance_Decision","does not give rise to a realistic prospect of a substantial lessening of competition"),
 ("F044","D06","CMA","value","","approximately USD 19.7 billion", "D06_CMA_PDF_Microsoft_Nuance_Decision","The consideration for the Merger is approximately USD 19.7 billion", "", ""),
 # ---------------- D07 Google / Fitbit
 ("F045","D07","EC","opened","2020-08-04","", "D07_EC_IP-20-1446","The European Commission has opened an in-depth investigation to assess the proposed acquisition of Fitbit by Google",
  "D07_EC_MEX-20-1454","The European Commission has opened an in-depth investigation to assess the proposed acquisition of Fitbit by Google"),
 ("F046","D07","EC","cleared_conditions","2020-12-17","", "D07_EC_IP-20-2484","The approval is conditional on full compliance with a commitments package offered by Google.",
  "D07_EC_MEX-20-2491","The approval is conditional on full compliance with a commitments package offered by Google."),
 # ---------------- D08 Meta / Kustomer
 ("F047","D08","CMA","opened","2021-07-30","", "D08_CMA_CASE","30 July 2021: The CMA announced the launch of its merger inquiry by notice to the Parties.",
  "D08_CMA_PDF_Notice","30 July 2021"),
 ("F048","D08","CMA","cleared","2021-09-27","", "D08_CMA_CASE","27 September 2021: The CMA has cleared the anticipated acquisition by Facebook, Inc. of Kustomer, Inc.",
  "D08_CMA_PDF_Facebook_Kustomer","does not give rise to a realistic prospect of a substantia"),
 ("F049","D08","EC","cleared_conditions","2022-01-27","", "D08_EC_IP-22-652","The approval is conditional on full compliance with commitments offered by Meta.",
  "D08_EC_MEX-22-670","The approval is conditional on full compliance with commitments offered by Meta."),
 ("F050","D08","EC","other","2023-11-13","commitments waived", "D08_EC_MEX-23-5726","The European Commission has waived, under the EU Merger Regulation, the commitments made by Meta", "", ""),
 # ---------------- D09 Meta (Facebook) / Giphy
 ("F051","D09","CMA","other","2020-05-15","Facebook completed the acquisition of Giphy", "D09_CMA_PDF_Facebook_GIPHY_Summary_of_P1","On 15 May 2020, Facebook, Inc. (Facebook) acquired GIPHY, Inc.",
  "D09_CMA_PDF_Facebook_GIPHY_Decision_to_refer","On 15 May 2020, Facebook, Inc. (Facebook) acquired GIPHY, Inc."),
 ("F052","D09","CMA","concerns","2021-03-25","", "D09_CMA_NEWS_facebook-s-purchase","The CMA has found that Facebook's completed acquisition of Giphy raises competition concerns",
  "D09_CMA_PDF_Facebook_GIPHY_Decision_to_refer","On 25 March 2021, the Competition and Markets Authority (CMA) decided"),
 ("F053","D09","CMA","provisional_concerns","2021-08-12","", "D09_CMA_NEWS_facebook-s-takeover","The CMA has provisionally found Facebook's merger with Giphy will harm competition",
  "D09_CMA_PDF_Facebook_GIPHY_Summary_of_Provis","Notified: 12 August 2021"),
 ("F054","D09","CMA","divestment_ordered","2021-11-30","", "D09_CMA_NEWS_cma-directs","The CMA requires Facebook (which has recently renamed itself 'Meta') to sell Giphy",
  "D09_CMA_PDF_Facebook_GIPHY_Remittal","On 30 November 2021, the Competition and Markets Authority (CMA) completed its original Phase 2 inquiry"),
 ("F055","D09","CMA","penalty","2022-02-04","£1.5 million (key staff departure breaches)", "D09_CMA_PDF_Meta_Penalty","it has imposed a penalty of £1.5 million",
  "D09_CMA_CASE","4 February 2022: The CMA has imposed a penalty on Meta Platforms, Inc."),
 ("F056","D09","CMA","penalty","2021","£50.5 million (breach of initial enforcement order)", "D09_CMA_NEWS_cma-directs","The CMA recently fined Facebook £50.5 million for breaching an initial enforcement order", "", ""),
 ("F057","D09","CAT","other","2022-06-14","CAT upheld CMA on 5 of 6 grounds", "D09_CMA_NEWS_cat-endorses","has upheld the Competition and Markets Authority's (CMA) decision on 5 of the 6 challenged grounds",
  "D09_CMA_CASE","the Competition Appeal Tribunal ordered the remittal"),
 ("F058","D09","CMA","divestment_ordered","2022-10-18","remittal decision", "D09_CMA_NEWS_cma-orders","The CMA finds that Meta's purchase of Giphy would limit choice for UK social media users",
  "D09_CMA_PDF_Facebook_GIPHY_Remittal","Notified: 18 October 2022"),
 ("F059","D09","CMA","other","2023-06-23","Giphy sold to Shutterstock", "D09_CMA_CASE","The purchase of Giphy, Inc. by Shutterstock, Inc. was approved by the CMA and completed on 23 June 2023.",
  "D09_CMA_PDF_Meta_GIPHY_case_closure","On 23 June 2023, Meta completed Giphy's sale to Shutterstock, Inc."),
 # ---------------- D10 AMD / Xilinx
 ("F060","D10","CMA","opened","2021-05-10","", "D10_CMA_CASE","10 May 2021: The CMA announced the launch of its merger inquiry by notice to the parties.",
  "D10_CMA_PDF","the anticipated acquisition by Advanced Micro Devices, Inc. of Xilinx, Inc."),
 ("F061","D10","CMA","cleared","2021-06-29","", "D10_CMA_CASE","29 June 2021: The CMA has cleared the anticipated acquisition by Advanced Micro Devices, Inc. of Xilinx, Inc.", "", ""),
 ("F062","D10","EC","cleared","2021-07-01","", "D10_EC_MEX","Commission clears acquisition of Xilinx by AMD", "", ""),
 # ---------------- D11 HPE / Juniper
 ("F063","D11","CMA","opened","2024-06-19","", "D11_CMA_CASE","19 June 2024: The CMA announced the launch of its merger inquiry by notice to the parties.",
  "D11_CMA_PDF","19 June 2024"),
 ("F064","D11","EC","cleared","2024-08-01","", "D11_EC_IP","The European Commission has approved unconditionally, under the EU Merger Regulation, the proposed acquisition of Juniper Networks",
  "D11_EC_MEX","The European Commission has approved unconditionally, under the EU Merger Regulation, the proposed acquisition of Juniper Networks"),
 ("F065","D11","CMA","cleared","2024-08-07","", "D11_CMA_CASE","7 August 2024: The CMA has cleared the anticipated acquisition by Hewlett Packard Enterprise Company of Juniper Networks, Inc.", "", ""),
 # ---------------- D12 NVIDIA / Mellanox
 ("F066","D12","EC","cleared","2019-12-20","", "D12_EC_MEX","the acquisition of Mellanox Technologies, Ltd. (\"Mellanox\") of Israel by NVIDIA Corporation", "", ""),
 # ---------------- D13 Microsoft / Inflection AI
 ("F067","D13","CMA","opened","2024-07-16","", "D13_CMA_CASE","16 July 2024: The CMA announced the launch of its merger inquiry by notice to the parties.",
  "D13_CMA_PDF_Commencement","16 July 2024"),
 ("F068","D13","CMA","cleared","2024-09-04","hiring of former Inflection employees", "D13_CMA_CASE","4 September 2024: The CMA has cleared Microsoft's hiring of certain former employees of Inflection",
  "D13_CMA_PDF_Summary","is a relevant merger situation falling within the merger control jurisdiction of the CMA but that the transaction does not giv"),
 # ---------------- D14 Amazon / Anthropic
 ("F069","D14","CMA","opened","2024-08-08","", "D14_CMA_CASE","8 August 2024: The CMA announced the launch of its merger inquiry by notice to the parties.",
  "D14_CMA_PDF_Commencement","8 August 2024"),
 ("F070","D14","CMA","not_qualifying","2024-09-27","", "D14_CMA_CASE","27 September 2024: The CMA has decided that Amazon's partnership with Anthropic does not qualify for investigation",
  "D14_CMA_PDF_Summary","Anthropic's UK turnover does not exceed £70 million"),
 ("F071","D14","CMA","value","2023-2024","$4 billion investment", "D14_CMA_PDF_Summary","A $4 billion investment by Amazon in Anthropic", "", ""),
 # ---------------- D15 Microsoft / OpenAI
 ("F072","D15","CMA","opened","2023-12-08","invitation to comment", "D15_CMA_NEWS","Invitation to comment launched by the CMA on the partnership between Microsoft and OpenAI.",
  "D15_CMA_CASE","8 December 2023: The CMA is considering whether it is or may be the case that Microsoft's partnership with OpenAI"),
 ("F073","D15","CMA","opened","2025-03-04","formal phase 1", "D15_CMA_CASE","4 March 2025: The CMA announced the launch of its merger inquiry by notice to the parties.",
  "D15_CMA_PDF_1_MS_OAI_Commencement","04 March 2025"),
 ("F074","D15","CMA","not_qualifying","2025-03-05","", "D15_CMA_CASE","5 March 2025: The CMA has decided that Microsoft's partnership with OpenAI does not qualify for investigation",
  "D15_CMA_PDF_1_MS_OAI_Summary","Decision on relevant merger situation"),
 ("F075","D15","CMA","value","","over $13 billion invested", "D15_CMA_PDF_1_MS_OAI_Summary","Microsoft is the largest investor in OpenAI, having invested over $13 billion", "", ""),
 # ---------------- H01 Synopsys / Ansys (HOLD-OUT deal: only known after upload)
 ("F076","H01","CMA","opened","2024-10-25","HOLD-OUT", "H01_CMA_CASE","25 October 2024: The CMA announced the launch of its merger inquiry by notice to the parties.",
  "H01_CMA_PDF_Commencement","25 October 2024"),
 ("F077","H01","CMA","concerns","2024-12-20","HOLD-OUT", "H01_CMA_NEWS","has found that Synopsys' proposed purchase of Ansys for $35 billion could reduce competition",
  "H01_CMA_CASE","20 December 2024: The CMA has decided, on the evidence currently available to it"),
 ("F078","H01","EC","cleared_conditions","2025-01-10","HOLD-OUT", "H01_EC","The approval is conditional upon full compliance with the commitments offered by the parties.", "", ""),
 ("F079","H01","CMA","cleared_conditions","2025-03-05","HOLD-OUT; undertakings in lieu", "H01_CMA_CASE","5 March 2025: The CMA has accepted undertakings in lieu of reference for the anticipated acquisition by Synopsys, Inc. of ANSYS, Inc.", "", ""),
]

COLS = ["fact_id", "deal_id", "regulator", "event", "date", "value_or_detail",
        "evidence_doc", "evidence_quote", "second_doc", "second_quote"]


def norm(s):
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def main():
    docs = list(csv.DictReader(open(ROOT / "data" / "documents.csv", encoding="utf-8")))
    docs = [d for d in docs if d["split"] != "synthetic"]
    texts = {}

    def resolve(prefix):
        hits = [d for d in docs if d["doc_id"].startswith(prefix)]
        if len(hits) != 1:
            return None, f"prefix '{prefix}' matched {len(hits)} documents"
        d = hits[0]
        if d["doc_id"] not in texts:
            texts[d["doc_id"]] = norm(load_document(ROOT / d["path"])["text"])
        return d, None

    # keep the checked_by names when regenerating
    old = ROOT / "data" / "fact_table.csv"
    checked = ({r["fact_id"]: r.get("checked_by", "") for r in csv.DictReader(open(old, encoding="utf-8-sig"))}
               if old.exists() else {})
    rows, problems = [], 0
    for f in F:
        row = dict(zip(COLS, f))
        d1, err = resolve(row["evidence_doc"])
        ok1 = d1 is not None and norm(row["evidence_quote"]) in texts[d1["doc_id"]]
        if d1 is None or not ok1:
            problems += 1
            print(f"[FAIL] {row['fact_id']} evidence: {err or 'quote not found in ' + d1['doc_id']}")
        row["evidence_doc"] = d1["doc_id"] if d1 else row["evidence_doc"]
        ok2 = False
        if row["second_doc"]:
            d2, err = resolve(row["second_doc"])
            ok2 = d2 is not None and norm(row["second_quote"]) in texts[d2["doc_id"]] and d2["doc_id"] != row["evidence_doc"]
            if not ok2:
                problems += 1
                print(f"[FAIL] {row['fact_id']} second source: {err or 'quote not found in ' + d2['doc_id']}")
            row["second_doc"] = d2["doc_id"] if d2 else row["second_doc"]
        row["quote_verified"] = ok1
        row["two_source"] = ok1 and ok2
        row["split"] = "holdout" if row["deal_id"] == "H01" or "HOLD-OUT" in row["value_or_detail"] else "corpus"
        row["checked_by"] = checked.get(row["fact_id"], "")   # filled in by the checker
        rows.append(row)

    out = ROOT / "data" / "fact_table.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    n2 = sum(r["two_source"] for r in rows)
    print(f"{len(rows)} facts, {sum(r['quote_verified'] for r in rows)} quotes verified, "
          f"{n2} confirmed by two sources, {problems} problems -> {out}")


if __name__ == "__main__":
    main()
