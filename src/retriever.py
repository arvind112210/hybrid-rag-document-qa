import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

_BI_ENCODER = None
_CROSS_ENCODER = None


def _get_bi_encoder() -> SentenceTransformer:
    global _BI_ENCODER
    if _BI_ENCODER is None:
        _BI_ENCODER = SentenceTransformer("all-MiniLM-L6-v2")
    return _BI_ENCODER


def _get_cross_encoder() -> CrossEncoder:
    global _CROSS_ENCODER
    if _CROSS_ENCODER is None:
        _CROSS_ENCODER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
    return _CROSS_ENCODER


def _build_faiss_index(chunks: list[dict]):
    encoder = _get_bi_encoder()
    texts = [c["text"] for c in chunks]
    emb = encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index, encoder


def retrieve_baseline(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    if not chunks:
        return []
    index, encoder = _build_faiss_index(chunks)
    q_emb = encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_emb, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            item = dict(chunks[idx])
            item["score"] = float(score)
            results.append(item)
    return results


def retrieve_hybrid_reranked(
    query: str,
    chunks: list[dict],
    top_k: int = 5,
    candidates_k: int = 12,
    rrf_k: int = 60,
) -> list[dict]:
    if not chunks:
        return []
    n = len(chunks)
    k_cand = min(candidates_k, n)

    # 1. BM25 keyword ranking
    tokenized_corpus = [c["text"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_top = np.argsort(bm25_scores)[::-1][:k_cand]

    # 2. FAISS semantic ranking
    index, encoder = _build_faiss_index(chunks)
    q_emb = encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    _, faiss_indices = index.search(q_emb, k_cand)
    faiss_top = [i for i in faiss_indices[0] if i >= 0]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores = {}
    for rank, idx in enumerate(bm25_top, start=1):
        rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
    for rank, idx in enumerate(faiss_top, start=1):
        rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)

    fused_indices = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)[:k_cand]
    candidate_chunks = [dict(chunks[i]) for i in fused_indices]

    # 4. Cross-Encoder ML reranking
    cross_encoder = _get_cross_encoder()
    pairs = [(query, c["text"]) for c in candidate_chunks]
    ce_scores = cross_encoder.predict(pairs)

    for c, s in zip(candidate_chunks, ce_scores):
        c["rerank_score"] = float(s)

    reranked = sorted(candidate_chunks, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[: min(top_k, len(reranked))]


if __name__ == "__main__":
    from ingest import load_and_chunk_pdfs

    data = load_and_chunk_pdfs()
    q = "What are human rights and dignity?"
    top = retrieve_hybrid_reranked(q, data, top_k=3)
    for r in top:
        print(f"Page {r['page']} | score={r['rerank_score']:.3f} | {r['text'][:90]}...")
