"""Print a few stored chunks so chunking can be checked by eye."""

from __future__ import annotations

import random

import chromadb

from ingest import CHROMA_DIR, COLLECTION_NAME


def main() -> None:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)
    stored = collection.get(include=["documents", "metadatas"])
    total = len(stored["ids"])
    if total == 0:
        print("No chunks stored yet. Run python ingest.py first.")
        return

    picks = random.sample(range(total), k=min(5, total))
    print(f"collection size: {total}")
    for index in picks:
        meta = stored["metadatas"][index] or {}
        print("-" * 60)
        print(f"{meta.get('filename')}  chunk {meta.get('chunk')}")
        print(stored["documents"][index])


if __name__ == "__main__":
    main()
