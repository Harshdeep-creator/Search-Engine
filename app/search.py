import json
import os
import re
from collections import Counter
from typing import List, Dict, Mapping, Optional

import faiss
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import OSA, Levenshtein
from sentence_transformers import SentenceTransformer
from loguru import logger

from app.analytics import queries_log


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

# Every indexed word, without punctuation and including short words.
# Used for typo checks; VOCAB_WORDS above only feeds tab completion.
WORD_RE = re.compile(r"[^\W_]+")

KNOWN_WORDS = {
    w for c in chunks for w in WORD_RE.findall(c["text"].lower())
}


# -------------------------------------------------
# Typo correction
# -------------------------------------------------

# Minimum fuzz.ratio (0-100) for a known word to count as a correction
CORRECTION_CUTOFF = 85

# Shorter words are never corrected: one edit turns "code" into "core"
MIN_CORRECTION_LENGTH = 5


def _needs_correction(word: str) -> bool:

    if word in KNOWN_WORDS or len(word) < MIN_CORRECTION_LENGTH:
        return False

    # Skip numbers/identifiers, and non-ASCII words (the index strips them)
    if not (word.isascii() and word.isalpha()):
        return False

    # A singular or plural of a known word is spelled correctly, even if the
    # documents only use the other form ("planet" vs "planets").
    if word + "s" in KNOWN_WORDS:
        return False

    return not (word.endswith("s") and word[:-1] in KNOWN_WORDS)


def _is_correction(word: str, candidate: str) -> bool:

    if fuzz.ratio(word, candidate) >= CORRECTION_CUTOFF:
        return True

    # Swapped neighbouring letters are a common typo that fuzz.ratio scores
    # too low ("nueral" -> "neural" is 83). A swap is 1 edit in OSA but 2 in
    # Levenshtein; checking both rejects substitutions ("train" -> "brain").
    return (
        OSA.distance(word, candidate) == 1
        and Levenshtein.distance(word, candidate) == 2
    )


def correct_query(query: str) -> str:
    """
    Return the query with misspelled words replaced, the rest left as typed.
    """

    def fix(match):

        word = match.group().lower()

        if not _needs_correction(word):
            return match.group()

        candidates = [w for w in KNOWN_WORDS if _is_correction(word, w)]

        # Break score ties alphabetically so the result is stable across runs
        return min(
            candidates,
            key=lambda w: (-fuzz.ratio(word, w), w),
            default=match.group(),
        )

    return WORD_RE.sub(fix, query)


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

def _match_past_query(
    query: str,
    history: Mapping[str, int],
) -> Optional[str]:
    """
    Most frequent past query that corrects this one word for word.
    """

    words = WORD_RE.findall(query.lower())
    matches = []

    for past, count in list(history.items()):

        past_words = WORD_RE.findall(past.lower())

        # Callers log a query before searching, so history contains typos,
        # including the current one. Only trust fully known past queries.
        if len(past_words) != len(words) or not KNOWN_WORDS.issuperset(past_words):
            continue

        if all(
            p == w or (_needs_correction(w) and _is_correction(w, p))
            for w, p in zip(words, past_words)
        ):
            matches.append((-count, past.strip()))

    return min(matches)[1] if matches else None


def did_you_mean(
    query: str,
    history: Optional[Mapping[str, int]] = None,
) -> Optional[str]:
    """
    Suggest a full corrected phrase, or None if there is nothing to correct.

    history maps past queries to their counts.
    """

    corrected = correct_query(query)

    if corrected.lower() == query.lower():
        return None

    return _match_past_query(query, history or {}) or corrected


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

    # 1. Expand (always the query as typed; corrections are only suggested)
    expanded = expand_query(query)

    # 2. Embed
    embeddings = model.encode(
        expanded,
        normalize_embeddings=True
    )

    # 3. Vector search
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

    # 4. Build results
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

    # 5. Suggestions
    suggestions = {
        "did_you_mean": did_you_mean(query, queries_log),
        "related_searches": [],
    }

    if not results or results[0]["score"] < 0.25:

        suggestions["related_searches"] = suggest_related_queries(query)

    return {
        "query": query,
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

        if s["did_you_mean"]:
            print(f"\nDid you mean: {s['did_you_mean']}?")

        if s["related_searches"]:
            print("\nRelated:")
            for q in s["related_searches"]:
                print(" •", q)

        print("\nResults:\n")

        for i, r in enumerate(out["results"], 1):

            print(f"{i}. [{r['score']}] {r['source']}")
            print(r["text"])
            print()
