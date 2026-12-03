"""rag_engine_bm25.py - a LIGHT RAG engine: BM25 keyword search written from scratch.

Why this exists: TensorFlow already uses most of the free server's memory. This engine needs
NO embedding model, NO onnxruntime, NO FAISS and NO LangChain, so it starts instantly,
uses very little memory and cannot crash the server with a native-library error.

Trade-off (be honest about it): it matches WORDS, not MEANING. "Grad-CAM heatmap" finds
text containing those words, but a question that uses completely different words than the
document will find nothing.

pip install streamlit pypdf docx2txt
Public functions (same as the other engines, so app.py needs only one import line):
    list_documents()  -> [file names]
    load_index()      -> index object (built once, then cached)
    search(question, index) -> (results, sources)
"""
import math
import os
import re
from collections import Counter

import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(APP_DIR, "documents")      # keep this name, lowercase (Linux is case-sensitive)
SUPPORTED = (".pdf", ".docx", ".txt", ".md")

CHUNK_SIZE, CHUNK_OVERLAP = 1000, 200
TOP_CHUNKS = 4          # chunks retrieved first (shown as Sources)
TOP_SENTENCES = 3       # best sentences shown
MIN_SCORE = 0.30        # a sentence must contain at least 30% of the question's important words
K1, B = 1.5, 0.75       # standard BM25 settings

STOPWORDS = set("""
a an the and or but if of to in on at by for with from as is are was were be been being it its this
that these those what which who whom how why when where do does did can could should would will may
might must not no than then so such into about over under between during also more most other some
any each both few many much very just i you he she we they them his her our your their
""".split())


# ---------------------------------------------------------------- files
def list_documents():
    if not os.path.isdir(DOCS_DIR):
        return []
    return [n for n in sorted(os.listdir(DOCS_DIR))
            if os.path.isfile(os.path.join(DOCS_DIR, n)) and n.lower().endswith(SUPPORTED)]


def docs_fingerprint():
    """Names + sizes + modified times. If it changes, the cached index is rebuilt."""
    items = []
    for name in list_documents():
        info = os.stat(os.path.join(DOCS_DIR, name))
        items.append((name, info.st_size, int(info.st_mtime)))
    return tuple(items)


def read_pieces(path):
    """Yield (file_name, page_number_or_None, text)."""
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        pages = PdfReader(path).pages
        total = len(pages)
        for number, page in enumerate(pages, start=1):
            text = page.extract_text() or ""
            parts = re.split(r"\n\s*References\s*\n", text, maxsplit=1, flags=re.IGNORECASE)
            # A "References" heading after the first 30% of the file = the bibliography starts here.
            if len(parts) > 1 and number > 0.3 * total:
                yield name, number, parts[0]
                return
            yield name, number, text
    elif ext == ".docx":
        import docx2txt
        yield name, None, docx2txt.process(path)
    elif ext in (".txt", ".md"):
        with open(path, encoding="utf-8") as f:
            yield name, None, f.read()


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        start += size - overlap
    return chunks


# ---------------------------------------------------------------- text -> tokens
def stem(word):
    """A very crude stemmer so 'highlights' and 'highlighted' both become 'highlight'."""
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        word = word[:-1]
    if word.endswith("ing") and len(word) - 3 >= 3:
        word = word[:-3]
    elif word.endswith("ed") and len(word) - 2 >= 3:
        word = word[:-2]
    return word


def tokenize(text):
    words = re.findall(r"\w+", text.lower())
    return [stem(w) for w in words if len(w) > 1 and w not in STOPWORDS]


# ---------------------------------------------------------------- index
@st.cache_resource(show_spinner=False)
def build_index(fingerprint):
    """`fingerprint` is the cache key: new/changed files -> new key -> rebuild."""
    chunks, labels = [], []
    for name in list_documents():
        try:
            for file_name, page, text in read_pieces(os.path.join(DOCS_DIR, name)):
                for part, piece in enumerate(chunk_text(text), start=1):
                    chunks.append(piece)
                    labels.append(f"{file_name} - page {page}" if page else f"{file_name} - part {part}")
        except Exception:
            continue                      # one broken file must not kill the whole app
    if not chunks:
        raise ValueError("No readable text found in the documents (scanned PDFs need OCR).")

    term_freqs = [Counter(tokenize(c)) for c in chunks]
    lengths = [sum(tf.values()) for tf in term_freqs]
    avg_len = (sum(lengths) / len(lengths)) or 1.0

    doc_freq = Counter()
    for tf in term_freqs:
        doc_freq.update(tf.keys())
    n = len(chunks)
    # IDF: rare words weigh more than common words
    idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    return {"chunks": chunks, "labels": labels, "term_freqs": term_freqs,
            "lengths": lengths, "avg_len": avg_len, "idf": idf}


def load_index():
    return build_index(docs_fingerprint())


# ---------------------------------------------------------------- search
def search(question, index, top_sentences=TOP_SENTENCES, min_score=MIN_SCORE):
    """Step 1: BM25 finds the best CHUNKS.  Step 2: their SENTENCES are ranked by how much of the
    question's important words they contain. 'score' = that coverage (0.0 to 1.0).
    Returns (results, sources)."""
    idf = index["idf"]
    q_terms = [t for t in dict.fromkeys(tokenize(question)) if t in idf]   # unique, known words only
    if not q_terms:
        return [], []

    chunk_scores = []
    for i, tf in enumerate(index["term_freqs"]):
        norm = K1 * (1 - B + B * index["lengths"][i] / index["avg_len"])
        score = 0.0
        for t in q_terms:
            f = tf.get(t, 0)
            if f:
                score += idf[t] * f * (K1 + 1) / (f + norm)
        chunk_scores.append(score)

    top = sorted(range(len(chunk_scores)), key=lambda i: chunk_scores[i], reverse=True)[:TOP_CHUNKS]
    top = [i for i in top if chunk_scores[i] > 0]
    if not top:
        return [], []
    sources = [{"label": index["labels"][i], "text": index["chunks"][i]} for i in top]

    total_idf = sum(idf[t] for t in q_terms)
    candidates, seen = [], set()
    for i in top:
        text = index["chunks"][i].replace("\n", " ")
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
            s = s.strip()
            if len(s) <= 30 or s in seen:          # overlapping chunks repeat sentences
                continue
            seen.add(s)
            words = set(tokenize(s))
            covered = sum(idf[t] for t in q_terms if t in words)
            if covered > 0:
                candidates.append((covered / total_idf, chunk_scores[i], s, index["labels"][i]))

    candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
    results = [{"text": s, "label": label, "score": coverage}
               for coverage, _, s, label in candidates if coverage >= min_score][:top_sentences]
    return results, (sources if results else [])
