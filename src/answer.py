"""Step 2c: build a grounded prompt from the retrieved chunks and get an answer.

CLI:   python src/answer.py "How many days of annual leave do I get?"
       python src/answer.py            (interactive loop)
"""
import os
import sys

import anthropic

try:  # load the key and model name from .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from retrieve import retrieve

MODEL_NAME = os.environ.get("MODEL_NAME", "claude-haiku-5-5")

SYSTEM_RULES = """You are a helpful internal policy assistant. Follow these three rules strictly:
1. Answer ONLY using the provided context chunks. Do not use outside knowledge or guess.
2. If the answer is not explicitly contained in the chunks, reply with "I don't know."
3. If documents conflict, always prefer current/active documents over ones marked "Archived" or "Superseded".
4. If two current documents give different rules for the same situation, say so, state both rules, and do not choose one.
5. If one chunk states what a rule is measured from and another chunk leaves it unspecified, treat the documents as unclear: say so, and give the answer under each reading instead of choosing one."""

def build_prompt(question: str, chunks: list[dict]) -> str:
    """Chunks labelled with source and section, followed by the question."""
    formatted = []
    for i, chunk in enumerate(chunks, start=1):
        label = f"[Chunk {i} | Source: {chunk['source']} | Section: {chunk['section']}]"
        formatted.append(f"{label}\n{chunk['text']}")

    context_block = "\n\n---\n\n".join(formatted)
    return f"CONTEXT:\n{context_block}\n\nQUESTION:\n{question}\n\nANSWER:"


def generate_answer(question: str, top_k: int = 5) -> dict:
    """Retrieve, prompt, call the model. Returns everything needed for scoring and logs."""
    chunks = retrieve(question, top_k=top_k)
    result = {"question": question, "model": MODEL_NAME, "chunks": chunks, "answer": "I don't know."}
    if not chunks:
        return result

    api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("API_KEY")
    if not api_key:
        raise RuntimeError("No API key found. Set ANTHROPIC_API_KEY (or API_KEY) in .env.")

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=4000,
        system=SYSTEM_RULES,
        messages=[{"role": "user", "content": build_prompt(question, chunks)}],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    result["stop_reason"] = response.stop_reason
    result["answer"] = text.strip() or "[EMPTY RESPONSE]"
    return result


def show(result: dict):
    print("\nAnswer:\n" + result["answer"])
    print("\nSources used: " + " | ".join(f"{c['source']}::{c['section']}" for c in result["chunks"]))
    print(f"\n[stop_reason: {result.get('stop_reason')}]")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(generate_answer(" ".join(sys.argv[1:])))
    else:
        print("RAG Answer Generator ready. Type a question (or 'exit' to quit).")
        while True:
            q = input("\nQuestion: ").strip()
            if q.lower() in {"exit", "quit", "q"}:
                break
            if q:
                show(generate_answer(q))
