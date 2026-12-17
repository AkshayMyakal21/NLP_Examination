"""Document loaders for JSON, HTML, PDF and TXT."""
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader


def clean_text(text: str) -> str:
    """Light normalisation: quotes, dashes, hyphenation and whitespace."""
    text = text.replace(" ", " ").replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    text = re.sub(r"-\n(\w)", r"\1", text)          # re-join words hyphenated across PDF lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _html_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    # keep paragraph structure
    blocks = [el.get_text(" ", strip=True) for el in soup.find_all(["h1", "h2", "h3", "p", "li", "td"])]
    blocks = [b for b in blocks if b]
    return "\n\n".join(blocks) if blocks else soup.get_text(" ", strip=True)


def _strings(obj):
    """All string values of any JSON structure (fallback for unknown JSON layouts)."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def load_json(path: Path) -> dict:
    """EC press-corner JSON has 'title' + 'html'. Other JSON files (uploaded by a user) may use 'text',
    'content' or 'body', or any other layout: then all string values are joined."""
    d = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        d = {"items": d}
    if d.get("html"):
        body = _html_text(d["html"])
    elif any(isinstance(d.get(k), str) for k in ("text", "content", "body")):
        body = next(d[k] for k in ("text", "content", "body") if isinstance(d.get(k), str))
        body = _html_text(body) if "<" in body and ">" in body else body
    else:
        body = "\n".join(s for s in _strings(d) if len(s.split()) > 3)
    title = d.get("title", path.stem) if isinstance(d.get("title"), str) else path.stem
    return {"title": title, "date": d.get("date", "") if isinstance(d.get("date"), str) else "",
            "url": d.get("url", "") if isinstance(d.get("url"), str) else "",
            "text": clean_text(title + "\n\n" + body)}


def load_html(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else path.stem
    date_tag = soup.find("meta", attrs={"name": "date"})
    return {"title": title, "date": date_tag["content"] if date_tag else "", "url": "",
            "text": clean_text(_html_text(raw))}


def load_pdf(path: Path) -> dict:
    reader = PdfReader(str(path))
    pages = [p.extract_text() or "" for p in reader.pages]
    text = clean_text("\n\n".join(pages))
    return {"title": path.stem, "date": "", "url": "", "text": text, "pages": len(pages)}


def load_txt(path: Path) -> dict:
    return {"title": path.stem, "date": "", "url": "",
            "text": clean_text(path.read_text(encoding="utf-8", errors="ignore"))}


LOADERS = {".json": load_json, ".html": load_html, ".htm": load_html, ".pdf": load_pdf, ".txt": load_txt}


def load_document(path) -> dict:
    path = Path(path)
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported format: {path.suffix} (supported: {sorted(LOADERS)})")
    doc = loader(path)
    doc["format"] = path.suffix.lower().lstrip(".")
    return doc
