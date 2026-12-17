"""Download the raw documents (EC press corner JSON, CMA HTML pages and PDF summaries) and write data/manifest.csv.

  python scripts/collect_data.py
"""
import csv, hashlib, io, json, re, time
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (university NLP coursework; non-commercial research)"}

EC_LICENCE = "CC BY 4.0 (European Commission reuse policy, Decision 2011/833/EU)"
CMA_LICENCE = "Open Government Licence v3.0"

# CMA attachments we keep: short documents written by the CMA itself
CMA_KEEP = re.compile(r"summary|overview|decision on relevant merger|notice of acceptance|"
                      r"undertakings|decision to refer|commencement notice|final decision", re.I)
CMA_SKIP = re.compile(r"response|submission|third part|market participant|public|consultation|"
                      r"timetable|extension|terms of reference|appendi|glossary|research|order|"
                      r"working paper|hearing|draft|notice of possible|invitation", re.I)
MAX_PDF_PAGES = 15
FETCH_DATE = date.today().isoformat()


def get(url, retries=5, **kw):
    """GET with a polite delay and retries (servers occasionally reset connections)."""
    for attempt in range(retries):
        time.sleep(0.5 + 2 * attempt)     # be polite; back off after failures
        try:
            r = requests.get(url, headers=HEADERS, timeout=60, **kw)
            r.raise_for_status()
            return r
        except requests.exceptions.ConnectionError as e:
            print(f"   retry {attempt + 1}/{retries} after connection error: {url[:80]}")
            if attempt == retries - 1:
                raise


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def html_to_text(html: str) -> str:
    return BeautifulSoup(html, "html.parser").get_text(" ", strip=True)


rows = []


def record(deal, doc_id, source, fmt, title, doc_date, url, licence, path: Path, data: bytes, note=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    rows.append({"doc_id": doc_id, "deal_id": deal["deal_id"], "source": source, "format": fmt,
                 "title": title.strip(), "date": doc_date, "url": url, "licence": licence,
                 "fetched": FETCH_DATE, "sha256": sha256(data),
                 "path": path.relative_to(ROOT).as_posix(),
                 "split": "holdout" if deal.get("holdout") else "corpus",
                 "synthetic": False, "note": note})
    print(f"  saved {doc_id:28s} {fmt:5s} {doc_date} {title[:70]}")


# ---------------------------------------------------------------- European Commission
def ec_search(text):
    url = "https://ec.europa.eu/commission/presscorner/api/search"
    return get(url, params={"language": "en", "text": text, "pagesize": 50}).json()["docuLanguageListResources"]


def ec_document(ref):
    url = "https://ec.europa.eu/commission/presscorner/api/documents"
    return get(url, params={"reference": ref, "language": "en"}).json()


def ec_daily_news_excerpt(html, keywords):
    """Daily News bulletins cover many topics. Keep only the item about our deal."""
    soup = BeautifulSoup(html, "html.parser")
    blocks, current = [], []
    for el in soup.find_all(["p", "h2", "h3", "ul"]):
        txt = el.get_text(" ", strip=True)
        strong = el.find("strong") if el.name == "p" else None
        # each Daily News item starts with <p><strong><a id="N"></a>Title</strong></p>
        is_heading = el.name in ("h2", "h3") or bool(
            strong and (strong.find("a", id=True) or strong.get_text(strip=True) == txt) and len(txt) < 400)
        if is_heading and current:
            blocks.append(current); current = []
        current.append(txt)
    if current:
        blocks.append(current)
    hits = [b for b in blocks if any(k in " ".join(b) for k in keywords)]
    return hits[0] if hits else None


def collect_ec(deal):
    if not deal["ec_query"]:
        return
    for item in ec_search(deal["ec_query"]):
        code, ref, title = item["docutype"]["code"], item["refCode"], item["title"]
        if code in ("IP", "STATEMENT"):
            if not any(k in title for k in deal["keywords"]):
                continue
            doc = ec_document(ref)
            res = doc["docuLanguageResource"]
            payload = {"reference": ref, "type": code, "title": res["title"], "date": item["eventDate"],
                       "url": f"https://ec.europa.eu/commission/presscorner/detail/en/{ref.lower().replace('/', '_')}",
                       "html": res["htmlContent"]}
            data = json.dumps(payload, ensure_ascii=False, indent=1).encode("utf-8")
            doc_id = f"{deal['deal_id']}_EC_{ref.replace('/', '-')}"
            record(deal, doc_id, "European Commission", "json", res["title"], item["eventDate"],
                   payload["url"], EC_LICENCE, RAW / "ec" / f"{doc_id}.json", data)
        elif code == "MEX":
            doc = ec_document(ref)
            excerpt = ec_daily_news_excerpt(doc["docuLanguageResource"]["htmlContent"], deal["keywords"])
            if not excerpt:
                continue
            title = excerpt[0][:150]
            if not any(k in " ".join(excerpt) for k in [deal["acquirer"], deal["acquirer"].upper()]):
                continue
            payload = {"reference": ref, "type": "MEX_EXCERPT", "title": title, "date": item["eventDate"],
                       "url": f"https://ec.europa.eu/commission/presscorner/detail/en/{ref.lower().replace('/', '_')}",
                       "html": "".join(f"<p>{p}</p>" for p in excerpt[1:]) or f"<p>{excerpt[0]}</p>"}
            data = json.dumps(payload, ensure_ascii=False, indent=1).encode("utf-8")
            doc_id = f"{deal['deal_id']}_EC_{ref.replace('/', '-')}"
            record(deal, doc_id, "European Commission", "json", title, item["eventDate"], payload["url"],
                   EC_LICENCE, RAW / "ec" / f"{doc_id}.json", data,
                   note="excerpt: only the item about this deal from the EC Daily News bulletin")


# ---------------------------------------------------------------- UK CMA
def collect_cma_news(deal):
    p = {"q": deal["cma_news_query"], "count": 15, "filter_organisations": "competition-and-markets-authority",
         "filter_content_store_document_type": "press_release", "fields[]": ["title", "link", "public_timestamp"]}
    for res in get("https://www.gov.uk/api/search.json", params=p).json().get("results", []):
        if not any(k.lower() in res["title"].lower() for k in deal["keywords"] + [deal["target"]]):
            continue
        slug = res["link"].rstrip("/").split("/")[-1]
        j = get("https://www.gov.uk/api/content" + res["link"]).json()
        d = (j.get("first_public_at") or j.get("public_updated_at") or "")[:10]
        html = (f"<html><head><meta charset='utf-8'><title>{j['title']}</title>"
                f"<meta name='date' content='{d}'></head><body><h1>{j['title']}</h1>"
                f"<p class='summary'>{j.get('description', '')}</p>{j['details'].get('body', '')}</body></html>")
        doc_id = f"{deal['deal_id']}_CMA_NEWS_{slug[:40]}"
        record(deal, doc_id, "UK CMA", "html", j["title"], d, "https://www.gov.uk" + res["link"], CMA_LICENCE,
               RAW / "cma_news" / f"{doc_id}.html", html.encode("utf-8"))


def collect_cma_case(deal, slug):
    j = get(f"https://www.gov.uk/api/content/cma-cases/{slug}").json()
    meta = j["details"].get("metadata", {})
    # 1) case page = official timeline of the investigation (HTML)
    html = (f"<html><head><meta charset='utf-8'><title>{j['title']}</title>"
            f"<meta name='date' content='{meta.get('closed_date') or j.get('public_updated_at', '')[:10]}'>"
            f"<meta name='opened' content='{meta.get('opened_date', '')}'>"
            f"<meta name='outcome' content='{meta.get('outcome_type', '')}'></head><body><h1>{j['title']}</h1>"
            f"{j['details'].get('body', '')}</body></html>")
    doc_id = f"{deal['deal_id']}_CMA_CASE_{slug[:40]}"
    record(deal, doc_id, "UK CMA", "html", j["title"] + " (case page)",
           meta.get("closed_date") or meta.get("opened_date", ""), f"https://www.gov.uk/cma-cases/{slug}",
           CMA_LICENCE, RAW / "cma_case" / f"{doc_id}.html", html.encode("utf-8"),
           note=f"outcome_type={meta.get('outcome_type', '')}")
    # 2) short CMA-written decision summaries (PDF)
    for att in j["details"].get("attachments", []):
        t, url = att.get("title", ""), att.get("url", "")
        if not url.endswith(".pdf") or not CMA_KEEP.search(t) or CMA_SKIP.search(t):
            continue
        try:
            data = get(url).content
            pages = len(PdfReader(io.BytesIO(data)).pages)
        except Exception as e:
            print("   skip", t, e); continue
        if pages > MAX_PDF_PAGES:
            print(f"   skip (too long: {pages} pages) {t}"); continue
        m = re.search(r"/media/[0-9a-f]+/(.+)\.pdf", url)
        fname = re.sub(r"[^A-Za-z0-9]+", "_", m.group(1))[:40] if m else sha256(data)[:10]
        doc_id = f"{deal['deal_id']}_CMA_PDF_{fname}"
        record(deal, doc_id, "UK CMA", "pdf", f"{j['title']}: {t}", "", url, CMA_LICENCE,
               RAW / "cma_pdf" / f"{doc_id}.pdf", data, note=f"{pages} pages")


def main():
    deals = json.loads((ROOT / "data" / "deals.json").read_text(encoding="utf-8"))
    for deal in deals:
        print(f"== {deal['deal_id']} {deal['acquirer']} / {deal['target']}")
        collect_ec(deal)
        collect_cma_news(deal)
        for slug in deal["cma_cases"]:
            collect_cma_case(deal, slug)
    # de-duplicate exact same file saved twice (same sha + same deal)
    seen, unique = set(), []
    for r in rows:
        key = (r["deal_id"], r["sha256"])
        if key not in seen:
            seen.add(key); unique.append(r)
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(unique[0].keys()))
        w.writeheader(); w.writerows(unique)
    print(f"\n{len(unique)} documents written to {MANIFEST}")


if __name__ == "__main__":
    main()
