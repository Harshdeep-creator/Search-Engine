from unittest.mock import patch

# app.search loads the embedding model on import. Stub it so the tests run
# offline; tests that search replace app.search.model themselves.
with patch("sentence_transformers.SentenceTransformer"):
    import app.search  # noqa: F401
