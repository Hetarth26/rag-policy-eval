"""Step 3: did retrieval bring back the right documents?

Run from the repo root:  python src/eval_retrieval.py

For each test question that has an expected source document:
  hit@3 = every expected source appears somewhere in the top 3 chunks
  top1  = the #1 chunk comes from an expected source
Unanswerable questions (source 'None') are listed separately with their best
distance, so you can later pick a threshold for "I don't know".
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retrieve import retrieve  # noqa: E402

TESTS_FILE = Path("data/tests/test_questions.csv")
OUT_FILE = Path("results/retrieval_baseline.csv")
TOP_K = 3

# Names used in the test CSV -> actual filenames
DOC_FILES = {
    "Annual Leave & Time Off Policy": "Annual_Leave_and_Time_Off_Policy.txt",
    "2026 Annual Performance Bonus Plan": "2026_Annual_Performance_Bonus_Plan.txt",
    "2025 Annual Performance Bonus Plan": "2025_Annual_Performance_Bonus_Plan.txt",
    "Remote Work & Home Office Policy": "Remote_Work_and_Home_Office_Policy.txt",
    "Expense Reimbursement Policy": "Expense_Reimbursement_Policy.txt",
    "External Contractor & Freelancer FAQ": "External_Contractor_and_Freelancer_FAQ.txt",
}


def expected_files(source_docs: str):
    """'A + B' -> {'A.txt', 'B.txt'}. 'None' -> empty set."""
    if source_docs.strip() == "None":
        return set()
    names = [n.replace("(partial)", "").strip() for n in source_docs.split(" + ")]
    return {DOC_FILES[n] for n in names}


def main():
    rows = list(csv.DictReader(TESTS_FILE.open(encoding="utf-8")))
    report = []

    for row in rows:
        expected = expected_files(row["source_docs"])
        chunks = retrieve(row["question"], top_k=TOP_K)
        got = [c["source"] for c in chunks]

        if expected:
            hit = expected.issubset(set(got))
            top1 = got[0] in expected
        else:
            hit = top1 = None  # unanswerable: nothing to hit

        report.append(
            {
                "id": row["id"],
                "category": row["category"],
                "hit@3": hit,
                "top1": top1,
                "best_distance": f"{chunks[0]['distance']:.4f}",
                "retrieved": " | ".join(f"{c['source']}::{c['section']}" for c in chunks),
                "expected": ", ".join(sorted(expected)) or "None",
            }
        )

    for r in report:
        flag = {True: "PASS", False: "FAIL", None: "n/a "}[r["hit@3"]]
        top = {True: "top1", False: "----", None: "    "}[r["top1"]]
        print(f"Q{r['id']:>2} {r['category']:<12} {flag} {top} dist={r['best_distance']}")

    scored = [r for r in report if r["hit@3"] is not None]
    print(f"\nhit@3: {sum(r['hit@3'] for r in scored)}/{len(scored)}")
    print(f"top1 : {sum(r['top1'] for r in scored)}/{len(scored)}")
    print("Failures:", [f"Q{r['id']}" for r in scored if not r["hit@3"]] or "none")

    OUT_FILE.parent.mkdir(exist_ok=True)
    with OUT_FILE.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0].keys()))
        w.writeheader()
        w.writerows(report)
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
