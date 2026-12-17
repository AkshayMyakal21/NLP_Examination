"""Generate train/validation questions for the intent router, with a leakage check against eval/queries.csv.

  python scripts/build_intent_data.py
"""
import csv, random, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
random.seed(13)

PAIRS = [("Oracle", "Cerner"), ("Cisco", "Splunk"), ("Salesforce", "Slack"), ("Intel", "Tower Semiconductor"),
         ("Qualcomm", "Autotalks"), ("IBM", "HashiCorp"), ("Microsoft", "LinkedIn"), ("Google", "Looker"),
         ("Amazon", "MGM"), ("Apple", "Shazam"), ("Facebook", "Instagram"), ("Uber", "Careem"),
         ("Thermo Fisher", "PPD"), ("Viasat", "Inmarsat"), ("Vodafone", "Three"), ("Booking", "eTraveli"),
         ("Synopsys", "Ansys"), ("Broadcom", "VMware"), ("Adobe", "Figma"), ("NVIDIA", "Arm"),
         ("Microsoft", "Activision Blizzard"), ("Amazon", "iRobot"), ("Meta", "Kustomer"), ("AMD", "Xilinx"),
         ("HPE", "Juniper"), ("Alphabet", "Anthropic"), ("Microsoft", "Mistral"), ("Nokia", "Infinera")]
REGS = ["the European Commission", "the EC", "the CMA", "the UK regulator", "Brussels", "the EU",
        "the Competition and Markets Authority", "the British competition authority", "the competition regulator"]
YEARS = ["2019", "2020", "2021", "2022", "2023", "2024", "2025"]
MONTHS = ["January", "March", "April", "June", "July", "September", "October", "December"]
TERMS = ["Statement of Objections", "undertakings in lieu", "Phase 2", "remedies", "commitments",
         "relevant merger situation", "Article 22 referral", "initial enforcement order", "interim order",
         "substantial lessening of competition", "final report", "issues statement"]
REFS = ["ME/7011/22", "IP/23/2705", "ME/6983/22", "M.10646", "ME 7101/24", "IP/22/7835"]
MISSING = ["the CEO's salary", "the share price", "the number of employees", "the headquarters address",
           "the termination fee", "the opinion of the US FTC", "China's SAMR decision", "the stock market reaction",
           "the lawyers who advised", "the integration plan", "next year's revenue", "the private phone number",
           "the board members' votes", "the court ruling in the United States"]

T = {
 "exact": [
  "Which documents mention the {term}?", "Find every document containing '{term}'.", "Show passages with the phrase {term}.",
  "What is case {ref} about?", "Which merger has reference {ref}?", "Look up {ref}.",
  "Find documents that mention {b}.", "List the documents containing the word {b}.",
  "Where does the term {term} appear for {a}/{b}?", "Quote the sentence that mentions {term} in the {a} case.",
  "What does the abbreviation {abbr} mean in the documents?", "Search for '{a} {b}' exactly.",
  "Which filing uses the words '{term}' together with {b}?", "Documents mentioning {a} and {term}",
 ],
 "semantic": [
  "Why was {reg} worried about {a} buying {b}?", "What harm did regulators expect from the {a} deal?",
  "Explain the competition problem with {a} taking over {b}.", "How could the {b} purchase hurt customers?",
  "What were the main concerns about this kind of tech takeover?", "Why do regulators care about big tech buying start-ups?",
  "In simple words, what was wrong with the {a}/{b} merger?", "What did the watchdog think about the {b} acquisition?",
  "Summarise the reasoning behind the decision on {b}.", "What problems did the authority see in the market after the deal?",
  "How would consumers be affected if {a} owned {b}?", "What is the competition story behind {a} and {b}?",
 ],
 "temporal": [
  "When did {reg} open its investigation into {a}/{b}?", "What happened to the {a}/{b} review in {year}?",
  "What changed between {month} and {month2} {year} in the {b} case?", "Which decision came first, the EC's or the CMA's on {b}?",
  "How long did the review of {a} buying {b} take?", "On what date was the {b} acquisition cleared?",
  "What was the timeline of the {a} {b} investigation?", "What is the most recent decision on {a}/{b}?",
  "Was {b} still under review in {year}?", "When was the deal between {a} and {b} abandoned?",
  "In which year did {reg} decide on {b}?", "What happened after {month} {year} in the {a} case?",
 ],
 "relationship": [
  "Who acquired {b}?", "Which companies has {a} bought?", "Who tried to buy {b}?",
  "Which firms did {a} acquire or partner with?", "Who is the buyer of {b}?", "Which company owns {b} now?",
  "Which regulators reviewed {a}'s deal with {b}?", "List all targets of {a} in the collection.",
  "Who sold {b} and to whom?", "Which companies are connected to {a} through acquisitions?",
  "What is the relationship between {a} and {b}?", "Which acquirer is linked to {b}?",
 ],
 "multi_hop": [
  "The company that bought {b} later tried to buy which other firm, and what happened?",
  "Which regulator blocked the deal involving the maker of {product}, and was it later changed?",
  "For the deal that {reg} cleared in {year}, what did the other regulator decide?",
  "Did the buyer of {b} have any other deal reviewed by {reg}, and with what outcome?",
  "Compare how the EC and the CMA treated {a}'s acquisition of {b}.",
  "How much more did {a} pay for {b} than for its other acquisition?",
  "Which deals did the EC and the CMA treat differently, and why?",
  "The company whose deal was cleared after phase 2 in {year} - what did Brussels decide about it?",
  "Which acquirer was investigated by both regulators and also had a partnership reviewed?",
  "After {reg} ordered a sale, what happened to the buyer's other acquisitions?",
 ],
 "contradiction": [
  "Was the {a}/{b} deal worth {v1} or {v2}?", "Did regulators approve or block {a}'s purchase of {b}?",
  "One document says the deal was cleared and another says blocked - which is right for {b}?",
  "Is the price of {b} {v1} or {v2}?", "Were there conflicting decisions on {a} and {b}?",
  "Did {reg} find concerns about {b} or not?", "Do the sources disagree about the {b} deal?",
  "Was it {a} or its renamed parent company that was ordered to sell {b}?",
  "Was the {b} approval conditional or unconditional?", "Why do the documents give different figures for {b}?",
  "Is it true that {reg} both cleared and blocked {b}?", "Which number is correct for the {a} fine?",
 ],
 "unanswerable": [
  "What is {missing} of {b}?", "What was {missing} after the {a} deal?", "Tell me {missing} for {a}.",
  "What did {missing_reg} decide about {a}/{b}?", "Who is the CEO of {b}?", "What is {a}'s share price today?",
  "How many employees does {b} have?", "What will {reg} decide next year about {a}?",
  "What is the private email address of the case officer?", "What did the US Department of Justice say about {b}?",
  "What were the exact terms of the confidential settlement between {a} and {b}?", "What is {missing}?",
 ],
}
PRODUCTS = ["Call of Duty", "Roomba", "Photoshop", "Figma Design", "Kindle", "Xbox", "Fitbit watches", "GIFs"]
VALUES = ["$61 billion", "$69 billion", "$20 billion", "$1.7 billion", "€1.56 billion", "£1.5 million", "£50.5 million", "$35 billion"]


def fill(t):
    a, b = random.choice(PAIRS)
    m1, m2 = random.sample(MONTHS, 2)
    v1, v2 = random.sample(VALUES, 2)
    return t.format(a=a, b=b, reg=random.choice(REGS), year=random.choice(YEARS), month=m1, month2=m2,
                    term=random.choice(TERMS), ref=random.choice(REFS), abbr=random.choice(["SLC", "ABK", "RVC", "EEA", "CRM"]),
                    product=random.choice(PRODUCTS), v1=v1, v2=v2, missing=random.choice(MISSING),
                    missing_reg=random.choice(["the US FTC", "China's SAMR", "the Japanese JFTC", "the DOJ"]))


def toks(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main():
    rows = set()
    per_intent = 50
    for intent, templates in T.items():
        made, tries = set(), 0
        while len(made) < per_intent and tries < 5000:
            made.add(fill(random.choice(templates))); tries += 1
        rows |= {(q, intent) for q in made}
    rows = sorted(rows)
    # leakage check against the evaluation queries
    evalq = [r["query"] for r in csv.DictReader(open(ROOT / "eval" / "queries.csv", encoding="utf-8"))]
    clean = []
    for q, intent in rows:
        jac = max(len(toks(q) & toks(e)) / len(toks(q) | toks(e)) for e in evalq)
        if jac < 0.6:
            clean.append((q, intent, round(jac, 2)))
    random.shuffle(clean)
    n_val = int(0.2 * len(clean))
    out = ROOT / "data" / "intent"
    out.mkdir(parents=True, exist_ok=True)
    for name, part in [("intent_val.csv", clean[:n_val]), ("intent_train.csv", clean[n_val:])]:
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["text", "label", "max_jaccard_to_eval"]); w.writerows(part)
    from collections import Counter
    print(f"kept {len(clean)} / {len(rows)} (removed {len(rows) - len(clean)} too similar to eval queries)")
    print("train:", len(clean) - n_val, "val:", n_val, Counter(i for _, i, _ in clean))
    print("max Jaccard to any eval query:", max(j for *_, j in clean))

    tmpl = ROOT / "eval" / "router_test_classmate.csv"
    if not tmpl.exists():
        with open(tmpl, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["text", "label", "author"])
            w.writerow(["# INSTRUCTIONS: a classmate who has NOT seen the training data writes 5-10 questions per label "
                        "(exact, semantic, temporal, relationship, multi_hop, contradiction, unanswerable) "
                        "in their own words, then deletes this line.", "", ""])


if __name__ == "__main__":
    main()
