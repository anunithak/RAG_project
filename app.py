import concurrent.futures
import streamlit as st
from rag_engine import answer_without_rag, answer_with_rag, load_vectorstore

st.set_page_config(
    page_title="VectorDB RAG Explorer",
    layout="centered",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
/* ── Hide sidebar chrome ── */
[data-testid="collapsedControl"],
[data-testid="stSidebar"] { display: none !important; }

/* ── White canvas ── */
.stApp { background-color: #ffffff; }
[data-testid="block-container"] {
    max-width: 860px;
    padding: 2.75rem 1.5rem 5rem;
}

/* ── Card containers ── */
[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #e5e7eb !important;
    border-radius: 14px !important;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04) !important;
    background: #ffffff;
}

/* ── Pill mode toggle ── */
[role="radiogroup"] {
    display: flex !important;
    flex-direction: row !important;
    align-items: center;
    background: #f1f5f9;
    border-radius: 10px;
    padding: 3px;
    gap: 2px;
    width: fit-content;
    margin: 0 auto 1.5rem;
}
[role="radiogroup"] > label {
    display: flex;
    align-items: center;
    border-radius: 7px;
    padding: 5px 20px !important;
    font-size: 0.875rem !important;
    color: #64748b !important;
    cursor: pointer;
    margin: 0 !important;
    white-space: nowrap;
    transition: all 0.1s ease;
}
[role="radiogroup"] > label:has(input:checked) {
    background: #ffffff !important;
    color: #0f172a !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1) !important;
    font-weight: 500 !important;
}
[role="radiogroup"] input[type="radio"] { display: none !important; }

/* ── Search button ── */
button[kind="primary"] {
    background-color: #0f172a !important;
    border-color: #0f172a !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
}
button[kind="primary"]:hover {
    background-color: #1e293b !important;
    border-color: #1e293b !important;
}
button[kind="primary"]:disabled {
    background-color: #94a3b8 !important;
    border-color: #94a3b8 !important;
}

/* ── Vertical divider column ── */
.divider-col { display: flex; justify-content: center; }
.v-line {
    width: 1px;
    background: #e5e7eb;
    min-height: 120px;
    margin: 0.5rem auto;
}
</style>
"""

# ── Cache vectorstore load ──
@st.cache_resource(show_spinner="Loading knowledge base…")
def _load():
    return load_vectorstore()

_load()
st.markdown(CSS, unsafe_allow_html=True)

# ── Session state init ──
for key, default in [
    ("ans_no", None), ("ans_rag", None), ("chunks", []), ("searched_query", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ─────────────────────────────────────────
# Header
# ─────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center;font-size:1.85rem;font-weight:700;"
    "color:#0f172a;margin:0 0 0.3rem;letter-spacing:-0.02em;'>"
    "VectorDB RAG Explorer</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;font-size:0.95rem;color:#64748b;"
    "margin:0 0 2rem;'>Compare LLM answers with and without retrieval&#8209;augmented generation.</p>",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────
# Query input
# ─────────────────────────────────────────
query = st.text_input(
    label="query",
    label_visibility="collapsed",
    placeholder="Ask about vector databases, HNSW, embeddings…",
)

# ─────────────────────────────────────────
# Mode selector (pill toggle)
# ─────────────────────────────────────────
mode = st.radio(
    label="mode",
    options=["Without RAG", "With RAG", "Compare Both"],
    index=2,
    horizontal=True,
    label_visibility="collapsed",
)

# ─────────────────────────────────────────
# Search button — centred
# ─────────────────────────────────────────
_, btn_col, _ = st.columns([3, 2, 3])
with btn_col:
    search = st.button(
        "Search",
        type="primary",
        use_container_width=True,
        disabled=not bool(query.strip()),
    )

# ─────────────────────────────────────────
# Fetch results (always both, in parallel)
# ─────────────────────────────────────────
if search and query.strip():
    with st.spinner("Thinking…"):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_no = pool.submit(answer_without_rag, query)
            f_rag = pool.submit(answer_with_rag, query, 5)
            st.session_state.ans_no = f_no.result()
            st.session_state.ans_rag, st.session_state.chunks = f_rag.result()
    st.session_state.searched_query = query

# ─────────────────────────────────────────
# Render helpers
# ─────────────────────────────────────────
def _panel_label(text: str, color: str):
    st.markdown(
        f"<p style='font-size:0.68rem;font-weight:600;letter-spacing:0.09em;"
        f"text-transform:uppercase;color:{color};margin:0 0 0.65rem;'>{text}</p>",
        unsafe_allow_html=True,
    )

def _clean_source(src: str) -> str:
    if "youtube" in src:
        return "YouTube transcript"
    if "weaviate" in src:
        return "weaviate.io"
    return src.split("/")[-1]

def _sources_line(chunks: list):
    if not chunks:
        return
    parts = []
    for c in chunks:
        name = _clean_source(c["source"])
        page = f" p.{c['page']}" if c["page"] != "N/A" else ""
        parts.append(f"{name}{page}")
    deduped = list(dict.fromkeys(parts))
    line = "&ensp;·&ensp;".join(f"<span>{p}</span>" for p in deduped)
    st.markdown(
        f"<p style='font-size:0.73rem;color:#9ca3af;margin:0.8rem 0 0;"
        f"line-height:1.5;'><span style='color:#cbd5e1;font-weight:500'>"
        f"Sources</span>&ensp;{line}</p>",
        unsafe_allow_html=True,
    )

def panel_no_rag():
    with st.container(border=True):
        _panel_label("Without RAG", "#dc2626")
        st.markdown(st.session_state.ans_no)

def panel_rag():
    with st.container(border=True):
        _panel_label("With RAG", "#16a34a")
        st.markdown(st.session_state.ans_rag)
        _sources_line(st.session_state.chunks)

# ─────────────────────────────────────────
# Render results
# ─────────────────────────────────────────
if st.session_state.searched_query:
    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    if mode == "Compare Both":
        col1, col_div, col2 = st.columns([10, 1, 10], gap="small")
        with col1:
            panel_no_rag()
        with col_div:
            st.markdown(
                "<div class='divider-col'><div class='v-line'></div></div>",
                unsafe_allow_html=True,
            )
        with col2:
            panel_rag()
    elif mode == "Without RAG":
        panel_no_rag()
    else:
        panel_rag()
