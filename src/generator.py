import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()


def _get_llm():
    groq_key = os.getenv("GROQ_API_KEY")
    google_key = os.getenv("GOOGLE_API_KEY")

    if groq_key:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0.0, api_key=groq_key)
    if google_key:
        return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=google_key)
    return None


def generate_answer(query: str, chunks: list[dict], min_rerank_score: float = -2.0) -> str:
    if not chunks:
        return "No relevant text found in the uploaded documents."

    if "rerank_score" in chunks[0] and chunks[0]["rerank_score"] < min_rerank_score:
        return "Not enough evidence in the uploaded documents to answer this reliably."

    context = "\n\n".join(
        f"[{c['source']}, Page {c['page']}]: {c['text']}" for c in chunks
    )

    llm = _get_llm()
    if llm is None:
        return (
            "No GROQ_API_KEY or GOOGLE_API_KEY found in .env. "
            "Top retrieved passage:\n\n" + context[:600]
        )

    prompt = (
        "Answer the question using ONLY the context below. "
        "Cite the source and page number like [Articles.pdf, Page 1]. "
        "If the answer is not in the context, say 'Not found in the uploaded documents.'\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\nAnswer:"
    )

    response = llm.invoke(prompt)
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return str(content)
