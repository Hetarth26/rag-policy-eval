"""Step 2b: query the ChromaDB index and return the top-k chunks.

CLI:   python src/retrieve.py "How many days of annual leave?"
       python src/retrieve.py            (interactive loop)
"""
import os
import sys

import chromadb
from chromadb.utils import embedding_functions

DB_DIR = os.environ.get("DB_DIR", "./chroma_db")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "northstar_handbook")

_collection = None  # loaded once, so looping over 25 questions stays fast


def get_collection():
    global _collection
    if _collection is None:
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        client = chromadb.PersistentClient(path=DB_DIR)
        _collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embed_fn,
        )
    return _collection


def retrieve(query: str, top_k: int = 3):
    """Return the top_k chunks as a list of dicts, best match first."""
    results = get_collection().query(query_texts=[query], n_results=top_k)

    chunks = []
    for rank, (doc, meta, dist) in enumerate(
        zip(results["documents"][0], results["metadatas"][0], results["distances"][0]),
        start=1,
    ):
        chunks.append(
            {
                "rank": rank,
                "text": doc,
                "source": meta["source"],
                "section": meta.get("section"),
                "distance": dist,
            }
        )
    return chunks


def print_results(query: str, chunks):
    print(f"\nQuery: {query}")
    print("-" * 60)
    if not chunks:
        print("No matching chunks found.")
        return
    for c in chunks:
        print(f"[{c['rank']}] {c['source']} | {c['section']} | Distance: {c['distance']:.4f}")
        print(c["text"])
        print("-" * 60)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        print_results(q, retrieve(q))
    else:
        print("RAG Retriever ready. Type a question (or 'exit' to quit).")
        while True:
            q = input("\nAsk a question: ").strip()
            if q.lower() in {"exit", "quit", "q"}:
                break
            if q:
                print_results(q, retrieve(q))
