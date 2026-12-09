"""Steps 4 + 6: run every test question end to end and write a results table.

Run from the repo root:  python src/run_all.py
Saves to runs/<timestamp>/results.csv (git-ignored). Copy a run you want to
publish into results/ and commit it.
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from answer import MODEL_NAME, generate_answer  # noqa: E402
from evaluate import JUDGE_MODEL, score_answer  # noqa: E402

TESTS_FILE = Path("data/tests/test_questions.csv")


def main():
    rows = list(csv.DictReader(TESTS_FILE.open(encoding="utf-8")))
    out_dir = Path("runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True)

    report = []
    for row in rows:
        result = generate_answer(row["question"])
        verdict = score_answer(row, result["answer"], result["chunks"])
        report.append(
            {
                "id": row["id"],
                "category": row["category"],
                "question": row["question"],
                "expected": row["expected_answer"],
                "answer": result["answer"].replace("\n", " "),
                "correct": verdict["correct"],
                "invented": verdict["invented"],
                "reason": verdict["reason"],
                "retrieved": " | ".join(f"{c['source']}::{c['section']}" for c in result["chunks"]),
                "model": MODEL_NAME,
                "judge": JUDGE_MODEL,
            }
        )
        mark = "PASS" if verdict["correct"] else "FAIL"
        print(f"Q{row['id']:>2} {row['category']:<12} {mark}  {verdict['reason']}")

    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0].keys()))
        w.writeheader()
        w.writerows(report)

    print(f"\nModel: {MODEL_NAME} | Judge: {JUDGE_MODEL}")
    for cat in ["direct", "multi-doc", "unanswerable"]:
        subset = [r for r in report if r["category"] == cat]
        print(f"{cat:<13}: {sum(r['correct'] for r in subset)}/{len(subset)}")
    print(f"Total        : {sum(r['correct'] for r in report)}/{len(report)}")
    print(f"Invented answers: {sum(r['invented'] for r in report)}")
    print("Failures:", [f"Q{r['id']}" for r in report if not r["correct"]] or "none")
    print(f"\nSaved to {out_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
