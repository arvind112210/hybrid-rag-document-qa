import sys
from pathlib import Path
import tempfile
import streamlit as st

sys.path.append(str(Path(__file__).parent / "src"))

from ingest import load_and_chunk_pdfs
from retriever import retrieve_baseline, retrieve_hybrid_reranked
from generator import generate_answer

st.set_page_config(page_title="Hybrid RAG Document QA", layout="centered")
st.title("Document QA with Hybrid Search & ML Reranking")

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Retrieval Mode", ["Hybrid + ML Reranker", "Baseline FAISS"])
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=6, value=3)
    uploaded_files = st.file_uploader("Upload PDFs (optional)", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    with tempfile.TemporaryDirectory() as tmpdir:
        for f in uploaded_files:
            Path(tmpdir, f.name).write_bytes(f.read())
        chunks = load_and_chunk_pdfs(tmpdir)
else:
    chunks = load_and_chunk_pdfs("data/sample_docs")

st.caption(f"Indexed {len(chunks)} chunks.")

query = st.text_input("Ask a question about your documents:", placeholder="e.g., What are human rights and dignity?")

if query:
    with st.spinner("Retrieving and generating answer..."):
        if mode == "Hybrid + ML Reranker":
            retrieved = retrieve_hybrid_reranked(query, chunks, top_k=top_k)
        else:
            retrieved = retrieve_baseline(query, chunks, top_k=top_k)

        answer = generate_answer(query, retrieved)

    st.subheader("Answer")
    st.write(answer)

    with st.expander("Retrieved Evidence & ML Scores"):
        for r in retrieved:
            score_val = r.get("rerank_score", r.get("score", 0.0))
            st.markdown(f"**{r['source']} — Page {r['page']}** | Score: {score_val:.3f}")
            st.write(r["text"])
            st.divider()
