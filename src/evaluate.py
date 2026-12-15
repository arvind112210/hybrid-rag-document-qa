from ingest import load_and_chunk_pdfs
from retriever import retrieve_baseline, retrieve_hybrid_reranked

EVAL_QUERIES = [
    {"question": "What are human rights and dignity?", "relevant_pages": [1]},
    {"question": "How are rights promoted through teaching and education?", "relevant_pages": [2]},
    {"question": "Why must human rights be protected by the rule of law?", "relevant_pages": [1]},
]


def evaluate_retriever(retrieve_fn, chunks: list[dict], k: int = 3) -> dict:
    recalls = []
    reciprocal_ranks = []

    for item in EVAL_QUERIES:
        target_pages = set(item["relevant_pages"])
        results = retrieve_fn(item["question"], chunks, top_k=k)
        retrieved_pages = [r["page"] for r in results]

        hit = any(p in target_pages for p in retrieved_pages)
        recalls.append(1.0 if hit else 0.0)

        rr = 0.0
        for rank, p in enumerate(retrieved_pages, start=1):
            if p in target_pages:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    return {
        f"Recall@{k}": sum(recalls) / len(recalls),
        "MRR": sum(reciprocal_ranks) / len(reciprocal_ranks),
    }


if __name__ == "__main__":
    chunks = load_and_chunk_pdfs()
    base_metrics = evaluate_retriever(retrieve_baseline, chunks, k=3)
    hybrid_metrics = evaluate_retriever(retrieve_hybrid_reranked, chunks, k=3)

    print("=== Retrieval Benchmark (Articles.pdf) ===")
    print(f"Baseline FAISS     -> Recall@3: {base_metrics['Recall@3']:.2f} | MRR: {base_metrics['MRR']:.2f}")
    print(f"Hybrid + Reranker  -> Recall@3: {hybrid_metrics['Recall@3']:.2f} | MRR: {hybrid_metrics['MRR']:.2f}")
