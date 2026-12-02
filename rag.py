"""Retrieve document chunks and answer questions with Claude."""

from __future__ import annotations

import os
from typing import Any

import anthropic
from dotenv import load_dotenv

from ingest import get_collection

load_dotenv()

DEFAULT_MODEL = "claude-sonnet-5-5"


def retrieve(question: str, k: int = 4) -> list[dict[str, Any]]:
    """Embed the question and return the top-k chunks with metadata."""
    _, collection, model = get_collection(load_model=True)
    if model is None:
        raise RuntimeError("Embedding model failed to load.")

    embedding = model.encode([question], show_progress_bar=False).tolist()
    result = collection.query(
        query_embeddings=embedding,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    chunks: list[dict[str, Any]] = []
    for text, meta, distance in zip(documents, metadatas, distances):
        meta = meta or {}
        chunks.append(
            {
                "text": text,
                "filename": meta.get("filename", ""),
                "chunk": meta.get("chunk", 0),
                "distance": distance,
            }
        )
    return chunks


def _build_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    """Tell Claude to stay inside the retrieved context."""
    if chunks:
        blocks = [
            f"[source: {item['filename']} | chunk {item['chunk']}]\n{item['text']}"
            for item in chunks
        ]
        context = "\n\n".join(blocks)
    else:
        context = "(no matching context)"

    return (
        "You answer questions about the user's personal documents.\n"
        "Use only the context below. If the answer is not in the context, "
        'reply with exactly: I don\'t know.\n'
        "Do not use outside knowledge. Mention the source filename when you use it.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )


def answer(question: str, k: int = 4) -> dict[str, Any]:
    """Return an answer grounded in retrieved chunks, plus the sources used."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing. Add it to .env.")

    chunks = retrieve(question, k=k)

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL),
        max_tokens=1024,
        messages=[{"role": "user", "content": _build_prompt(question, chunks)}],
    )
    text = "\n".join(
        block.text for block in message.content if getattr(block, "type", "") == "text"
    ).strip()
    sources = sorted({item["filename"] for item in chunks if item["filename"]})
    return {"answer": text, "sources": sources, "chunks": chunks}


if __name__ == "__main__":
    question = input("Question: ").strip()
    if not question:
        raise SystemExit("No question entered.")
    result = answer(question)
    print()
    print(result["answer"])
    print()
    print("Sources:", ", ".join(result["sources"]) or "(none)")
