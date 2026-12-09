# RAG Policy Q&A: built and tested like a QA engineer

A small retrieval-augmented generation (RAG) app over a set of HR policy
documents, with a repeatable test suite that measures where it fails.

## Why this project
Most RAG demos show it working. This one shows how to test it: retrieval
quality, answer correctness, grounding, refusal on unanswerable questions,
and resistance to prompt injection.

## Status
- [x] Test questions written before any code (`data/tests/test_questions.csv`)
- [ ] Basic pipeline (ingest, retrieve, answer)
- [ ] Retrieval evaluation
- [ ] Answer evaluation
- [ ] Adversarial tests (prompt injection, conflicting docs, chunk boundaries)
- [ ] One-command test run + results table
- [ ] Write-up

## Test set
25 questions: 15 direct, 5 multi-document, 5 unanswerable. Includes a known
conflict between two documents (Q20) and an archived-vs-current trap (Q6).

## Run it
_TODO once `src/run_all.py` works._

## Results
_TODO: baseline vs after-changes table._

## What failed and what I changed
_TODO: this is the most valuable section._

## Notes
Documents are fictional sample policies. No real company data.
