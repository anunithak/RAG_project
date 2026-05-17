"""
One-time script: build chroma_db_rag/ from all 4 sources.
Run with: python build_vectorstore.py
"""
import os
os.environ["USER_AGENT"] = "rag-project"

from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from youtube_transcript_api import YouTubeTranscriptApi

PERSIST_DIR = "./chroma_db_rag"
COLLECTION_NAME = "rag_pipeline_knowledge"

# --- Load all 4 sources ---

# Source 1: Pinecone PDF (root-level)
print("Loading Source 1: pinecone_vector_database.pdf ...")
pdf1 = PyPDFLoader("data/pinecone_vector_database.pdf").load()
print(f"  {len(pdf1)} pages")

# Source 2: Weaviate blog
print("Loading Source 2: Weaviate blog ...")
web = WebBaseLoader("https://weaviate.io/blog/what-is-a-vector-database").load()
print(f"  {len(web[0].page_content)} characters")

# Source 3: HNSW paper PDF
print("Loading Source 3: data/hnsw.pdf ...")
pdf2 = PyPDFLoader("data/hnsw.pdf").load()
print(f"  {len(pdf2)} pages")

# Source 4: YouTube transcript
YOUTUBE_ID = "vXOXtZ_2ars"
print(f"Loading Source 4: YouTube {YOUTUBE_ID} ...")
ytt = YouTubeTranscriptApi()
transcript_list = ytt.fetch(YOUTUBE_ID)
full_text = " ".join(t.text for t in transcript_list)
yt_doc = Document(
    page_content=full_text,
    metadata={"source": f"youtube_{YOUTUBE_ID}"}
)
print(f"  {len(full_text)} characters")

all_docs = pdf1 + web + pdf2 + [yt_doc]
print(f"\nTotal raw documents: {len(all_docs)}")

# --- Chunk ---
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]
)
chunks = splitter.split_documents(all_docs)
print(f"Total chunks: {len(chunks)}")

# Chunk count per source
from collections import Counter
source_counts = Counter()
for c in chunks:
    src = c.metadata.get("source", "unknown")
    if "pinecone" in src:
        source_counts["pinecone_vector_database.pdf"] += 1
    elif "weaviate" in src:
        source_counts["weaviate_blog"] += 1
    elif "hnsw" in src.lower():
        source_counts["hnsw.pdf"] += 1
    elif "youtube" in src:
        source_counts[f"youtube_{YOUTUBE_ID}"] += 1
    else:
        source_counts[src] += 1
print("\nChunks per source:")
for src, count in source_counts.items():
    print(f"  {src}: {count}")

# --- Embed and store ---
print("\nLoading embedding model ...")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print(f"Building ChromaDB at '{PERSIST_DIR}' ...")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory=PERSIST_DIR,
    collection_name=COLLECTION_NAME,
)
print(f"Done. Stored {vectorstore._collection.count()} chunks.")
