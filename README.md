# VectorDB RAG Explorer

A Retrieval-Augmented Generation (RAG) pipeline built on top of ChromaDB and LangChain, with a Streamlit UI that lets you compare Claude's answers with and without retrieval side by side. The knowledge base covers vector databases and HNSW indexing across four curated sources; the niche HNSW queries are where the difference between RAG and no-RAG becomes most visible.

## Requirements

- Python 3.9+
- An [Anthropic API key](https://console.anthropic.com/)

## Setup

```bash
# 1. Clone the repo
git clone <repo-url>
cd RAG_project

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
echo "ANTHROPIC_API_KEY=your_key_here" > .env

# 5. Build the vector store (one-time, takes ~1–2 minutes)
python build_vectorstore.py

# 6. Launch the app
streamlit run app.py
```

The app opens at **http://localhost:8501**.

## Data sources

| Source | Type | Content |
|--------|------|---------|
| `data/pinecone_vector_database.pdf` | PDF (22 pages) | Pinecone's guide to vector databases |
| `https://weaviate.io/blog/what-is-a-vector-database` | Web page | Weaviate's conceptual overview |
| `data/hnsw.pdf` | PDF (13 pages) | Original HNSW paper — Malkov & Yashunin (arXiv 1603.09320) |
| YouTube `vXOXtZ_2ars` | Transcript | "HNSW Parameters Explained: ef_search, M & ef_construction" |

`build_vectorstore.py` chunks all four sources (500 chars / 100 overlap) and stores 354 embeddings in `chroma_db_rag/` using `sentence-transformers/all-MiniLM-L6-v2`.

## Project structure

```
RAG_project/
├── data/
│   ├── hnsw.pdf                          # HNSW paper (arXiv 1603.09320)
│   └── pinecone_vector_database.pdf      # Pinecone vector DB guide
│
├── rag_engine.py                         # Core logic: load_vectorstore, retrieve_top_k,
│                                         #   build_rag_prompt, answer_without_rag, answer_with_rag
├── app.py                                # Streamlit UI (mode selector, side-by-side comparison)
├── build_vectorstore.py                  # One-time ingestion script → writes chroma_db_rag/
├── RAG_Pipeline.ipynb                    # End-to-end demo notebook (retrieval + RAG vs no-RAG)
├── RAG_Embeddings_VectorSearch.ipynb     # Original notebook: embeddings, chunking, similarity metrics
│
├── requirements.txt
├── .env.example                          # Copy to .env and fill in ANTHROPIC_API_KEY
└── .gitignore
```
