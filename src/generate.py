"""Answer generation with Qwen2.5-Instruct, plus a closed-book baseline."""
import re
import time
from functools import lru_cache

import config


@lru_cache(maxsize=2)
def get_generator(model_name=None):
    from transformers import pipeline
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    return pipeline("text-generation", model=model_name or config.LLM_MODEL, device="cpu")


def ask_llm(prompt, max_new_tokens=None, model_name=None):
    gen = get_generator(model_name)
    out = gen([{"role": "user", "content": prompt}], max_new_tokens=max_new_tokens or config.MAX_NEW_TOKENS,
              do_sample=False)
    return out[0]["generated_text"][-1]["content"].strip()


def count_tokens(text, model_name=None):
    return len(get_generator(model_name).tokenizer.encode(text))


def build_context(hits, max_words=None):
    """Numbered passages with source and date, cut to a word budget."""
    max_words = max_words or config.MAX_CONTEXT_WORDS
    parts, used = [], 0
    for i, h in enumerate(hits, 1):
        words = h["text"].split()
        if used + len(words) > max_words:
            words = words[: max(0, max_words - used)]
        if not words:
            break
        used += len(words)
        parts.append(f"[{i}] ({h['source']}, {h['date'] or 'date unknown'}) {' '.join(words)}")
    return "\n\n".join(parts)


RAG_PROMPT = (
    "You answer questions about merger reviews by the European Commission and the UK CMA.\n"
    "Rules:\n"
    "1. Use ONLY the numbered context below. Do not use outside knowledge.\n"
    "2. After each sentence, cite the passage number(s) in square brackets, e.g. [2].\n"
    "3. If the context does not contain the answer, reply exactly: I don't know.\n"
    "4. If passages disagree, state both versions with their source and date.\n"
    "Answer in at most three sentences.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
)

CLOSED_BOOK_PROMPT = ("Question about a merger review: {question}\n"
                      "Answer in at most two sentences. If you do not know, reply exactly: I don't know.")


def generate_answer(question, hits, max_words=None, model_name=None, max_new_tokens=None):
    t0 = time.time()
    context = build_context(hits, max_words)
    prompt = RAG_PROMPT.format(context=context, question=question)
    answer = ask_llm(prompt, max_new_tokens, model_name)
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 0 < int(n) <= len(hits)})
    return {"answer": answer, "context": context, "prompt_tokens": count_tokens(prompt, model_name),
            "citations": [hits[i - 1]["doc_id"] for i in cited], "seconds": round(time.time() - t0, 2)}


def closed_book_answer(question, model_name=None):
    t0 = time.time()
    a = ask_llm(CLOSED_BOOK_PROMPT.format(question=question), 80, model_name)
    return {"answer": a, "seconds": round(time.time() - t0, 2)}
