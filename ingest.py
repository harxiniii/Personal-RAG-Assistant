"""Load PDFs and text files, chunk them, and store embeddings in ChromaDB."""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "personal_docs"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
ADD_BATCH = 64

_client: chromadb.PersistentClient | None = None
_collection: Collection | None = None
_model: SentenceTransformer | None = None


def load_text(path: Path) -> str:
    """Read a PDF or plain-text file into one string."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character windows."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    step = size - overlap
    while start < len(cleaned):
        piece = cleaned[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(cleaned):
            break
        start += step
    return chunks


def file_already_ingested(collection: Collection, filename: str) -> bool:
    """True when this filename already has at least one stored chunk."""
    existing = collection.get(where={"filename": filename}, limit=1, include=["metadatas"])
    return bool(existing["ids"])


def source_files(data_dir: Path) -> list[Path]:
    """PDFs and .txt files sitting directly in data/."""
    if not data_dir.is_dir():
        return []
    return sorted(
        path
        for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt"}
    )


def get_collection(
    load_model: bool = True,
) -> tuple[chromadb.PersistentClient, Collection, SentenceTransformer | None]:
    """Open the persistent collection, and the embedding model when needed."""
    global _client, _collection, _model
    if _client is None or _collection is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    if load_model and _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _client, _collection, _model


def ingest() -> int:
    """Embed new files and return how many chunks were added."""
    _, collection, model = get_collection(load_model=True)
    if model is None:
        raise RuntimeError("Embedding model failed to load.")
    added = 0

    for path in source_files(DATA_DIR):
        if file_already_ingested(collection, path.name):
            print(f"skip (already ingested): {path.name}")
            continue

        chunks = chunk_text(load_text(path))
        if not chunks:
            print(f"skip (no text): {path.name}")
            continue

        for start in range(0, len(chunks), ADD_BATCH):
            batch = chunks[start : start + ADD_BATCH]
            ids = [f"{path.name}::{start + i}" for i in range(len(batch))]
            metadatas = [
                {"filename": path.name, "chunk": start + i} for i in range(len(batch))
            ]
            embeddings = model.encode(batch, show_progress_bar=False).tolist()
            collection.add(
                ids=ids,
                documents=batch,
                metadatas=metadatas,
                embeddings=embeddings,
            )

        added += len(chunks)
        print(f"added {len(chunks)} chunks from {path.name}")

    print(f"chunks added: {added}")
    return added


if __name__ == "__main__":
    ingest()
