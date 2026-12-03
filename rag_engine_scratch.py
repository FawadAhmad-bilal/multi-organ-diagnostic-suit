import os
import re

import numpy as np
import streamlit as st
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(APP_DIR, "documents")      # keep this name, lowercase (Linux is case-sensitive)
SUPPORTED = (".pdf", ".docx", ".txt", ".md")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_CHUNKS = 4
TOP_SENTENCES = 3
MIN_SCORE = 0.25        # weaker matches are hidden. Tune it for your documents.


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


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return FastEmbedEmbeddings(model_name=EMBED_MODEL)


def remove_references(docs):
    """Drop the bibliography: from the page with a 'References' heading to the end of the file.
    Ignored in the first 30% of the file so a table of contents is not mistaken for it."""
    cleaned, total = [], len(docs)
    for n, d in enumerate(docs):
        parts = re.split(r"\n\s*References\s*\n", d.page_content, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) > 1 and n >= 0.3 * total:
            d.page_content = parts[0]
            cleaned.append(d)
            break
        cleaned.append(d)
    return cleaned


# ---------------------------------------------------------------- index
@st.cache_resource(show_spinner=False)
def build_index(fingerprint):
    """`fingerprint` is the cache key: new/changed files -> new key -> rebuild."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    all_chunks = []

    for filename in list_documents():
        path = os.path.join(DOCS_DIR, filename)
        ext = os.path.splitext(filename)[1].lower()
        try:
            if ext == ".pdf":
                docs = remove_references(PyPDFLoader(path).load())
            elif ext == ".docx":
                docs = Docx2txtLoader(path).load()
            else:
                docs = TextLoader(path, encoding="utf-8").load()
        except Exception:
            continue                      # one broken file must not kill the whole app

        chunks = splitter.split_documents(docs)
        for i, c in enumerate(chunks, start=1):
            if ext == ".pdf":
                c.metadata["label"] = f"{filename} - page {c.metadata.get('page', 0) + 1}"
            else:
                c.metadata["label"] = f"{filename} - part {i}"
        all_chunks.extend(chunks)

    all_chunks = [c for c in all_chunks if c.page_content.strip()]
    if not all_chunks:
        raise ValueError("No readable text found in the documents (scanned PDFs need OCR).")
    return FAISS.from_documents(all_chunks, get_embeddings())


def load_index():
    return build_index(docs_fingerprint())


# ---------------------------------------------------------------- search
def search(question, index, top_sentences=TOP_SENTENCES, min_score=MIN_SCORE):
    """Step 1: find the best CHUNKS.  Step 2: re-rank their SENTENCES for precise citations.
    Returns (results, sources): results = best sentences, sources = the chunks they came from."""
    hits = index.similarity_search(question, k=TOP_CHUNKS)
    sources = [{"label": h.metadata.get("label", "Document"), "text": h.page_content} for h in hits]

    sentences, labels, seen = [], [], set()
    for src in sources:
        text = src["text"].replace("\n", " ")
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
            s = s.strip()
            if len(s) > 30 and s not in seen:          # overlapping chunks repeat sentences
                seen.add(s)
                sentences.append(s)
                labels.append(src["label"])
    if not sentences:
        return [], []

    embeddings = get_embeddings()
    q = np.array(embeddings.embed_query(question))
    sv = np.array(embeddings.embed_documents(sentences))
    scores = (sv @ q) / np.maximum(np.linalg.norm(sv, axis=1) * np.linalg.norm(q), 1e-10)

    results = [{"text": sentences[j], "label": labels[j], "score": float(scores[j])}
               for j in np.argsort(scores)[::-1][:top_sentences] if scores[j] >= min_score]
    return results, (sources if results else [])
