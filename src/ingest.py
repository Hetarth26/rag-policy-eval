"""Step 2a/2b: load documents, chunk by '##' heading, index into ChromaDB.

Run from the repo root:  python src/ingest.py
"""
import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import MarkdownHeaderTextSplitter

DOCS_DIR = Path("data/documents")
DB_DIR = os.environ.get("DB_DIR", "./chroma_db")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "northstar_handbook")
EXTRA_DOCS_DIR = os.environ.get("EXTRA_DOCS_DIR")  # optional: extra documents, e.g. adversarial ones


def load_and_chunk(docs_dir: Path):
    """Split each file by '##' heading; prepend the document header to every chunk."""
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "document_title"), ("##", "section")],
        strip_headers=False,  # keep the section heading inside the chunk text
    )

    all_chunks = []
    for file_path in sorted(docs_dir.glob("*.txt")):
        raw_text = file_path.read_text(encoding="utf-8")

        # Title + Status / Applies To lines that sit before the first '##'
        header = raw_text.split("\n## ")[0].strip()

        for idx, doc in enumerate(splitter.split_text(raw_text)):
            if "section" not in doc.metadata:  # skip the header-only chunk
                continue
            all_chunks.append(
                {
                    "id": f"{file_path.stem}_chunk_{idx}",
                    "text": f"{header}\n\n{doc.page_content.strip()}",
                    "metadata": {
                        "source": file_path.name,
                        "chunk_index": idx,
                        **doc.metadata,
                    },
                }
            )
    return all_chunks


def main():
    if not DOCS_DIR.exists():
        raise FileNotFoundError(f"Folder '{DOCS_DIR}' not found. Run from the repo root.")

    txt_files = list(DOCS_DIR.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in '{DOCS_DIR}'.")

    print("1. Loading and chunking .txt files...")
    chunks = load_and_chunk(DOCS_DIR)
    if EXTRA_DOCS_DIR:
        chunks += load_and_chunk(Path(EXTRA_DOCS_DIR))
        print(f"   (including extra documents from {EXTRA_DOCS_DIR})")
    print(f"   Created {len(chunks)} chunks from {len(txt_files)} files.")

    print("2. Initialising local embedding model & ChromaDB...")
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=DB_DIR)

    # Reset on re-runs so you don't create duplicate chunks
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
    )

    print("3. Storing chunks in vector database...")
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    print(f"   Successfully indexed {collection.count()} chunks into '{DB_DIR}'.\n")

    # Smoke test
    test_query = "Who approves an expense over £1,000?"
    print(f"4. Running retrieval check for: '{test_query}'")
    results = collection.query(query_texts=[test_query], n_results=2)

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print(f"   -> Source: {meta['source']} | Section: {meta.get('section')} | Distance: {dist:.4f}")
        print(f"      Preview: {doc.splitlines()[0]} ...\n")


if __name__ == "__main__":
    main()
