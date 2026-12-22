# Semantic Search Engine

A semantic search engine that uses sentence embeddings and FAISS to retrieve relevant documents based on the meaning of a query rather than exact keyword matches.

## Features

- Semantic search using sentence-transformer embeddings.
- Fast similarity search using FAISS.
- Automatic query correction and related search suggestions.
- Document ingestion and text preprocessing.
- Incremental indexing of new document chunks.
- Command-line and Streamlit interfaces.
- Query analytics and result tracking.

## Requirements

- Python
- pip

## Installation

Clone the repository:

```bash
git clone https://github.com/Harshdeep-creator/Search-Engine.git
cd Search-Engine
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

For the Streamlit web interface, install Streamlit separately:

```bash
python -m pip install streamlit
```

## How It Works

The project follows a document ingestion, indexing, and search workflow:

1. **Document ingestion:** Documents stored in `data/docs/` are loaded, preprocessed, and split into smaller chunks.
2. **Indexing:** The chunks are converted into vector embeddings using Sentence Transformers and stored in a FAISS index for efficient similarity search.
3. **Searching:** User queries are converted into embeddings and matched against the indexed documents to retrieve relevant results.

## Setup and Usage

Run the following commands in order.

### 1. Ingest Documents

```bash
python -m app.ingest
```

This processes the documents in `data/docs/` and saves the resulting chunks to `data/index/chunks.json`.

### 2. Build the Search Index

```bash
python -m app.index
```

This generates embeddings for new chunks and creates or updates the FAISS index and associated metadata in `data/index/`.

### 3. Run the Command-Line Interface

```bash
python -m app.main
```

Enter search queries when prompted. Type `exit` or `quit` to close the interface.

### 4. Run the Streamlit Web Interface

```bash
streamlit run streamlit.py
```

Streamlit will start a local server and provide a URL to access the application in your browser.

## Embedding Model

The project uses `sentence-transformers/all-MiniLM-L6-v2` to generate semantic embeddings.

The model is downloaded automatically the first time it is required. It is a relatively large download, so the initial setup may take some time depending on your internet connection.

## Notes

- Document ingestion should be completed before building the search index.
- The search interfaces require the processed chunks and FAISS index to be available.
- If new documents are added, run the ingestion and indexing steps again.
- The repository includes sample documents and a prebuilt index in `data/`.