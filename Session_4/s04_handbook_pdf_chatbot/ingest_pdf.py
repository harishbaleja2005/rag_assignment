import os
import json
import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "class_handbook.pdf")
CHROMA_DIR = os.path.join(BASE_DIR, "handbook_pdf_chroma")
COLLECTION_NAME = "handbook_pdf"


def chunk_words(text: str, chunk_size: int = 100, overlap: int = 20) -> list:
    words = text.split()
    if not words:
        return []
    stride = chunk_size - overlap
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += stride
    return chunks


def ingest_pdf(pdf_path: str = PDF_PATH, chroma_dir: str = CHROMA_DIR) -> dict:
    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    records = []
    chunk_id = 1

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = (page.extract_text() or "").strip()
        if not raw_text:
            continue  # Skip empty pages
        for ch_text in chunk_words(raw_text, chunk_size=100, overlap=20):
            records.append({
                "id": str(chunk_id),
                "document": ch_text,
                "metadata": {"page": page_idx, "chunk_id": chunk_id}
            })
            chunk_id += 1

    texts = [r["document"] for r in records]
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        embs = model.encode(texts, normalize_embeddings=True).astype("float32")
        backend = "all-MiniLM-L6-v2"
    except Exception:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        X = vec.fit_transform(texts).toarray().astype(np.float32)
        rng = np.random.RandomState(42)
        proj = rng.normal(0, 1, size=(X.shape[1], 384)).astype(np.float32)
        raw = X @ proj
        embs = (raw / (np.linalg.norm(raw, axis=1, keepdims=True) + 1e-12)).astype("float32")
        backend = "local-tfidf-proj-384"

    os.makedirs(chroma_dir, exist_ok=True)
    try:
        import chromadb
        client = chromadb.PersistentClient(path=chroma_dir)
        col = client.get_or_create_collection(name=COLLECTION_NAME)
        col.upsert(
            ids=[r["id"] for r in records],
            documents=texts,
            embeddings=embs.tolist(),
            metadatas=[r["metadata"] for r in records]
        )
    except ImportError:
        for i, r in enumerate(records):
            r["embedding"] = embs[i].tolist()
        store = {"collection_name": COLLECTION_NAME, "backend": backend, "records": records}
        with open(os.path.join(chroma_dir, f"{COLLECTION_NAME}.json"), "w", encoding="utf-8") as f:
            json.dump(store, f)

    print(f"Pages read: {total_pages} | Chunks stored in '{COLLECTION_NAME}': {len(records)} (backend: {backend})")
    return {"pages": total_pages, "chunks": len(records), "backend": backend}


if __name__ == "__main__":
    ingest_pdf()
