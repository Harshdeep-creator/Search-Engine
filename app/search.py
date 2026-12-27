import json
import os
import re
from collections import Counter
from typing import List, Dict, Optional

import faiss
import numpy as np
from rapidfuzz import process, fuzz
from sentence_transformers import SentenceTransformer
from loguru import logger


# -------------------------------------------------
# Paths
# -------------------------------------------------

INDEX_DIR = "data/index"

CHUNKS_PATH = os.path.join(INDEX_DIR, "chunks.json")
META_PATH = os.path.join(INDEX_DIR, "metadata.json")
FAISS_PATH = os.path.join(INDEX_DIR, "faiss.index")


# -------------------------------------------------
# Load assets (once)
# -------------------------------------------------

logger.info("Loading semantic search assets")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
index = faiss.read_index(FAISS_PATH)

with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

with open(META_PATH, "r", encoding="utf-8") as f:
    meta_raw = json.load(f)

    if isinstance(meta_raw, list):
        metadata = {str(i): m for i, m in enumerate(meta_raw)}
    else:
        metadata = meta_raw


logger.info(f"Loaded {len(chunks)} indexed chunks")


# -------------------------------------------------
# Vocabulary
# -------------------------------------------------

VOCAB = Counter()

for c in chunks:
    for w in c["text"].lower().split():
        if len(w) > 3:
            VOCAB[w] += 1

VOCAB_WORDS = list(VOCAB.keys())


# -------------------------------------------------
# Typo correction
# -------------------------------------------------

def correct_query(query: str) -> str:

    words = query.lower().split()
    fixed = []

    for w in words:

        cutoff = 70 if len(w) <= 5 else 85

        match = process.extractOne(
            w,
            VOCAB_WORDS,
            scorer=fuzz.ratio,
            score_cutoff=cutoff,
        )

        fixed.append(match[0] if match else w)

    return " ".join(fixed)


# -------------------------------------------------
# Query expansion
# -------------------------------------------------

SYNONYMS = {
    "ai": ["artificial intelligence", "machine learning"],
    "ml": ["machine learning"],
    "deep": ["deep learning", "neural networks"],
    "black hole": ["singularity", "event horizon"],
}


def expand_query(query: str) -> List[str]:

    expanded = [query]
    q = " ".join(query.lower().split())

    for key, values in SYNONYMS.items():
        if re.search(rf"\b{re.escape(key)}\b", q):
            expanded.extend(values)

    return list(set(expanded))


# -------------------------------------------------
# Related queries
# -------------------------------------------------

def suggest_related_queries(query: str, k: int = 3) -> List[str]:

    emb = model.encode([query], normalize_embeddings=True)

    D, I = index.search(
        np.array(emb).astype("float32"),
        k * 2
    )

    suggestions = set()

    for idx in I[0]:

        idx = int(idx)

        if idx < 0 or idx >= len(chunks):
            continue

        text = chunks[idx]["text"]

        phrase = " ".join(text.split()[:6]).lower()

        suggestions.add(phrase)

        if len(suggestions) >= k:
            break

    return list(suggestions)


# -------------------------------------------------
# Did you mean
# -------------------------------------------------

def did_you_mean(query: str) -> List[str]:

    matches = process.extract(
        query,
        VOCAB_WORDS,
        scorer=fuzz.token_sort_ratio,
        limit=3
    )

    return [
        m[0] for m in matches
        if m[1] >= 75 and m[0] != query
    ]


# -------------------------------------------------
# Autocomplete (best effort)
# -------------------------------------------------

def setup_autocomplete():

    try:
        import readline
    except ImportError:
        logger.warning("Autocomplete not supported in this terminal")
        return

    words = sorted(VOCAB_WORDS)

    def completer(text, state):

        matches = [
            w for w in words
            if w.startswith(text.lower())
        ]

        if state < len(matches):
            return matches[state]

        return None

    readline.set_completer(completer)
    readline.parse_and_bind("tab: complete")


# -------------------------------------------------
# Search pipeline
# -------------------------------------------------

def search(
    query: str,
    top_k: int = 5,
    filters: Optional[Dict] = None,
) -> Dict:

    original = query

    # 1. Correct
    fixed = correct_query(query)

    # 2. Expand
    expanded = expand_query(fixed)

    # 3. Embed
    embeddings = model.encode(
        expanded,
        normalize_embeddings=True
    )

    # 4. Vector search
    scores = {}

    for emb in embeddings:

        D, I = index.search(
            np.array([emb]).astype("float32"),
            top_k
        )

        for idx, score in zip(I[0], D[0]):

            if idx == -1:
                continue

            scores[idx] = max(
                score,
                scores.get(idx, 0)
            )

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]

    # 5. Build results
    results = []

    for idx, score in ranked:

        idx = int(idx)

        if idx < 0 or idx >= len(chunks):
            continue

        meta = metadata.get(str(idx), {})

        # Filters
        if filters:

            if "date" in filters:
                if meta.get("date") != filters["date"]:
                    continue

            if "type" in filters:
                if meta.get("type") != filters["type"]:
                    continue

        results.append({
            "score": round(float(score), 4),
            "source": meta.get("source", "unknown"),
            "date": meta.get("date"),
            "type": meta.get("type"),
            "text": chunks[idx]["text"][:300] + ("..." if len(chunks[idx]["text"]) > 300 else "")
        })

    # 6. Suggestions
    suggestions = {
        "corrected_query": fixed if fixed != original else None,
        "did_you_mean": did_you_mean(original),
        "related_searches": [],
    }

    if not results or results[0]["score"] < 0.25:

        suggestions["related_searches"] = suggest_related_queries(fixed)

    return {
        "query": original,
        "results": results,
        "suggestions": suggestions,
    }


# -------------------------------------------------
# CLI tester
# -------------------------------------------------

if __name__ == "__main__":

    setup_autocomplete()

    while True:

        query = input("\nSearch query (or 'exit'): ").strip()

        if query.lower() in {"exit", "quit"}:
            break

        out = search(query)

        s = out["suggestions"]

        if s["corrected_query"]:
            print(f"\nCorrected → {s['corrected_query']}")

        if s["did_you_mean"]:
            print("\nDid you mean:")
            for q in s["did_you_mean"]:
                print(" •", q)

        if s["related_searches"]:
            print("\nRelated:")
            for q in s["related_searches"]:
                print(" •", q)

        print("\nResults:\n")

        for i, r in enumerate(out["results"], 1):

            print(f"{i}. [{r['score']}] {r['source']}")
            print(r["text"])
            print()
