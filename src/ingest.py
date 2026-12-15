from pathlib import Path
from pypdf import PdfReader


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def load_and_chunk_pdfs(folder_path: str = "data/sample_docs") -> list[dict]:
    docs = []
    for pdf_path in sorted(Path(folder_path).glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            for chunk_idx, chunk in enumerate(chunk_text(raw_text)):
                docs.append({
                    "id": f"{pdf_path.name}_p{page_idx}_c{chunk_idx}",
                    "text": chunk,
                    "source": pdf_path.name,
                    "page": page_idx,
                })
    return docs


if __name__ == "__main__":
    chunks = load_and_chunk_pdfs()
    print(f"Total chunks created: {len(chunks)}")
    if chunks:
        print("Sample chunk:", chunks[0])
