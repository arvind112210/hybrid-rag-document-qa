# Document Question-Answering System with Hybrid Search & ML Reranking

A lightweight, end-to-end **Retrieval-Augmented Generation (RAG)** and **Information Retrieval (ML)** application that answers questions from PDF documents with exact page citations.

Instead of relying solely on basic vector similarity search, the system combines **BM25 lexical search** and **FAISS dense vector search** via **Reciprocal Rank Fusion (RRF)**, scores candidate passages with a **Cross-Encoder ML reranker**, filters out low-confidence matches, and generates grounded answers using **Google Gemini** or **Groq**.

---

## Key Features

* **Hybrid Retrieval (`BM25 + FAISS + RRF`):** Captures both exact keywords/symbols (via `rank-bm25`) and semantic meaning (via `all-MiniLM-L6-v2` embeddings in `faiss-cpu`), merging rankings with Reciprocal Rank Fusion.
* **Cross-Encoder ML Reranking:** Re-scores top candidate `(question, chunk)` pairs using `cross-encoder/ms-marco-MiniLM-L6-v2` to surface the most relevant evidence at the top.
* **Confidence Thresholding & Grounded Citations:** Rejects low-confidence matches (`rerank_score < -2.0`) to reduce hallucinations and instructs the LLM to cite exact `[filename, Page X]` references.
* **Offline Retrieval Benchmark:** Includes an evaluation script measuring **Recall@k** and **Mean Reciprocal Rank (MRR)** comparing Baseline FAISS against Hybrid + Cross-Encoder Reranking.
* **Interactive Streamlit UI:** Supports uploading custom PDFs, toggling between `Hybrid + ML Reranker` and `Baseline FAISS`, adjusting `Top-K` chunks, and inspecting raw chunk text and ML relevance scores.

---

## Project Structure

```text
Question-Answering-System-using-RAG-main/
├── data/
│   └── sample_docs/
│       └── Articles.pdf      # Default sample document for quick testing & benchmarking
├── src/
│   ├── ingest.py             # Page-level PDF text extraction and overlapping chunking
│   ├── retriever.py          # Baseline FAISS + Hybrid (BM25 + FAISS + RRF) + Cross-Encoder reranker
│   ├── generator.py          # Confidence check, prompt grounding, and Gemini / Groq answer generation
│   └── evaluate.py           # Offline retrieval benchmark (Recall@k and MRR)
├── app.py                    # Streamlit web interface
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Retrieval Benchmark Results

Evaluated on `data/sample_docs/Articles.pdf` (`k = 3`):

| Retrieval Pipeline | Recall@3 | MRR (Mean Reciprocal Rank) |
| :--- | :---: | :---: |
| **Baseline FAISS (`all-MiniLM-L6-v2`)** | 1.00 | 0.83 |
| **Hybrid (BM25 + FAISS + RRF) + Cross-Encoder Reranker** | **1.00** | **1.00** |

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Create a `.env` file in the project root and add **either** your Google Gemini API key **or** your Groq API key:

```dotenv
GOOGLE_API_KEY=your_gemini_api_key_here
# GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run the Streamlit App

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser, ask questions against the default sample PDF, or upload your own PDF files from the sidebar.

### 4. Run the Offline ML Evaluation

```bash
python src/evaluate.py
```

---

## Tech Stack

* **Retrieval & ML:** `sentence-transformers` (`all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L6-v2`), `faiss-cpu`, `rank-bm25`, `numpy`
* **LLM Orchestration:** `langchain`, `langchain-google-genai` (`gemini-3.5-flash-lite`), `langchain-groq` (`llama-3.1-8b-instant`)
* **Document Parsing & UI:** `pypdf`, `streamlit`, `python-dotenv`