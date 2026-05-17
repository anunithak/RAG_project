import os
os.environ["USER_AGENT"] = "rag-project"

from dotenv import load_dotenv
load_dotenv()

import anthropic
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PERSIST_DIR = "./chroma_db_rag"
COLLECTION_NAME = "rag_pipeline_knowledge"
MODEL = "claude-sonnet-4-6"

_embedding_model = None
_vectorstore = None
_client = None


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _embedding_model


def load_vectorstore():
    """Load the persisted ChromaDB collection 'rag_pipeline_knowledge'."""
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=_get_embedding_model(),
            collection_name=COLLECTION_NAME,
        )
    return _vectorstore


def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    return _client


def retrieve_top_k(query: str, k: int = 5) -> list[dict]:
    """Embed query and return top-k chunks with text, source, page, and score."""
    vs = load_vectorstore()
    results = vs.similarity_search_with_score(query, k=k)
    return [
        {
            "text": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", "N/A"),
            "score": round(score, 4),
        }
        for doc, score in results
    ]


def build_rag_prompt(query: str, chunks: list[dict]) -> str:
    """Build a prompt that instructs the model to answer only from the provided context."""
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        src = chunk["source"]
        page = chunk["page"]
        loc = f"page {page}" if page != "N/A" else "no page"
        context_parts.append(f"[{i}] Source: {src} ({loc})\n{chunk['text']}")
    context = "\n\n---\n\n".join(context_parts)
    return (
        "You are a knowledgeable assistant. Answer the question using ONLY the provided context below.\n"
        "If the answer is not contained in the context, say clearly: "
        "\"I don't have enough information in the provided context to answer this question.\"\n"
        "Do not use any prior knowledge beyond what is given.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        "ANSWER:"
    )


def answer_without_rag(query: str) -> str:
    """Send the raw query to Claude with no context. Returns the answer string."""
    client = _get_client()
    message = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": query}],
    )
    return message.content[0].text


def answer_with_rag(query: str, k: int = 5) -> tuple[str, list[dict]]:
    """Retrieve top-k chunks, build RAG prompt, call Claude. Returns (answer, chunks)."""
    chunks = retrieve_top_k(query, k=k)
    prompt = build_rag_prompt(query, chunks)
    client = _get_client()
    message = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text, chunks
