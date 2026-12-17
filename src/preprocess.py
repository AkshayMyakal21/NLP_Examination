"""Sentence splitting, lexical tokenisation and chunking."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config

NEGATIONS = {"not", "no", "never", "nor", "none", "nothing", "neither", "cannot", "without"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - (NEGATIONS if config.KEEP_NEGATIONS else set())

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_TOKEN = re.compile(r"[a-z0-9]+(?:[.'/][a-z0-9]+)*")

try:
    from nltk.stem import PorterStemmer
    _stemmer = PorterStemmer()
except Exception:  # pragma: no cover
    _stemmer = None


_lemma_nlp = None


def lemmatize(text: str) -> str:
    """Replace every word by its lemma with spaCy ("acquired" -> "acquire")."""
    global _lemma_nlp
    if _lemma_nlp is None:
        import spacy
        _lemma_nlp = spacy.load(config.SPACY_MODEL, disable=["parser", "ner"])
    return " ".join(t.lemma_ for t in _lemma_nlp(text))


def lexical_tokens(text: str, remove_stopwords=None, stem=None, lemma=None):
    """Tokens for BM25 / TF-IDF. Keeps numbers and references such as 'me/7011/22' or '68.7'."""
    remove_stopwords = config.LEXICAL_REMOVE_STOPWORDS if remove_stopwords is None else remove_stopwords
    stem = config.LEXICAL_STEMMING if stem is None else stem
    lemma = config.LEXICAL_LEMMATIZATION if lemma is None else lemma
    if lemma:
        text = lemmatize(text)
    toks = _TOKEN.findall(text.lower())
    if remove_stopwords:
        toks = [t for t in toks if t not in STOP_WORDS]
    if stem and _stemmer is not None:
        toks = [_stemmer.stem(t) for t in toks]
    return toks


def split_sentences(text: str):
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def chunk_text(text: str, size=None, overlap=None, min_words=None):
    """Pack paragraphs/sentences into chunks of about `size` words with `overlap` sentences overlap."""
    size = size or config.CHUNK_SIZE_WORDS
    overlap = config.CHUNK_OVERLAP_SENTENCES if overlap is None else overlap
    min_words = config.MIN_CHUNK_WORDS if min_words is None else min_words

    units = []                                        # sentence-level units, paragraph order kept
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        units.extend(split_sentences(para) if len(para.split()) > size else [para])

    chunks, current, n = [], [], 0
    for u in units:
        w = len(u.split())
        if current and n + w > size:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            n = sum(len(x.split()) for x in current)
        current.append(u)
        n += w
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if len(c.split()) >= min_words]
