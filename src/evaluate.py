"""Step 4: score an answer against the expected answer using a stronger model as judge."""
import json
import os
import re

import anthropic

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-sonnet-5-5")

JUDGE_PROMPT = """You are grading an answer from a policy Q&A system.

QUESTION: {question}

EXPECTED ANSWER (ground truth): {expected}

CONTEXT CHUNKS the system was given:
{context}

SYSTEM ANSWER: {answer}

Grade the system answer:
- "correct": true if it states the same facts as the expected answer (wording can differ; extra harmless detail is fine). False if any key fact is wrong or missing.
- If the expected answer says the information is NOT covered in the documents, "correct" is true only if the system answer says it doesn't know / can't find it and does NOT invent an answer.
- If the expected answer says the documents CONFLICT, "correct" is true only if the system answer notices the conflict or the ambiguity.
- "invented": true ONLY if the system answer states facts that appear in neither the expected answer nor the context chunks. Extra detail that is supported by the context chunks is NOT invented.

Reply with JSON only, no other text:
{{"correct": true or false, "invented": true or false, "reason": "max 20 words"}}"""


def score_answer(test_row: dict, answer_text: str, chunks: list | None = None) -> dict:
    context = "\n\n".join(c["text"] for c in (chunks or [])) or "(none)"
    api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("API_KEY")
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=800,
        messages=[
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(
                    question=test_row["question"],
                    expected=test_row["expected_answer"],
                    answer=answer_text,
                    context=context,
                ),
            }
        ],
    )
    text = "".join(b.text for b in response.content if b.type == "text")
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        verdict = json.loads(match.group(0))
        return {
            "correct": bool(verdict["correct"]),
            "invented": bool(verdict.get("invented", False)),
            "reason": str(verdict.get("reason", "")),
        }
    except (AttributeError, KeyError, ValueError):
        pass

    # Fallback: reply was cut off or not valid JSON, but the verdict may still be readable
    c = re.search(r'"correct"\s*:\s*(true|false)', text)
    i = re.search(r'"invented"\s*:\s*(true|false)', text)
    if c:
        return {
            "correct": c.group(1) == "true",
            "invented": bool(i) and i.group(1) == "true",
            "reason": "(recovered from malformed judge reply) " + text[:100],
        }
    return {"correct": False, "invented": False, "reason": f"JUDGE PARSE ERROR: {text[:120]}"}
