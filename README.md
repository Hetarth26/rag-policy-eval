# RAG Policy Q&A: built and tested like a QA engineer

A small retrieval-augmented generation (RAG) app that answers questions from a set of HR policy documents, plus a repeatable test suite that measures where it fails.

Most RAG demos show the app working. This project is about testing one: retrieval quality, answer correctness, refusing to answer when the documents don't say, handling conflicting documents, and resisting prompt injection. The test questions were written before any pipeline code.

The documents are fictional sample policies for an imaginary company ("Northstar Labs"). No real company data is used.

## What's in the repo

```
data/documents/            6 fictional policy documents (leave, bonus 2025 + 2026, expenses, remote work, contractors)
data/tests/                25 test questions with expected answers and source documents
data/adversarial/          poisoned documents and injection test questions
src/ingest.py              splits documents by heading and indexes them
src/retrieve.py            returns the top-k matching chunks for a question
src/answer.py              builds a grounded prompt and gets an answer from the model
src/eval_retrieval.py      checks whether the right documents were retrieved
src/evaluate.py            LLM-as-judge scoring of answers
src/run_all.py             runs all 25 questions end to end and saves a results table
src/run_injection.py       prompt-injection test runner
results/                   saved run tables
```

## How it works

- **Chunking:** each document is split by `##` heading, and the document title plus its `Status` and `Applies To` lines are added to every chunk. Without that, the "Eligibility" chunks of the 2025 and 2026 bonus plans look almost identical.
- **Retrieval:** a local embedding model (`all-MiniLM-L6-v2`) with ChromaDB. Top 5 chunks per question.
- **Answering:** `claude-haiku-5-5`, told to answer only from the chunks, say "I don't know" if the answer isn't there, and prefer current documents over archived ones.
- **Judging:** `claude-sonnet-5-5` compares each answer to the expected answer and the retrieved chunks. The judge is a stronger model than the one being tested.

## Test set

25 questions: 15 direct, 5 that need more than one document, and 5 the documents can't answer. Some are built as traps, for example:

- Q6 asks for the *current* bonus target. The archived 2025 plan says 10% and the 2026 plan says 12%.
- Q17 needs the 2026 eligibility cut-off. Retrieval ranks the wrong chunk first.
- Q20 depends on two policies that describe the same 60-day window differently.
- Q21-25 have no answer in the documents. The right behaviour is "I don't know".

## Results

**Retrieval** (top 3, document level): hit@3 21/21, top-1 19/21. The two top-1 misses were Q17 and Q24.

**Answers** (judge: Sonnet, 3 runs of the pipeline configuration shown):

| Configuration | Score | Failures |
|---|---|---|
| top_k = 3, first version of the judge | 23/25 | Q18, Q20 |
| top_k = 5, fixed judge | 24/25, 0 invented | Q20 |
| top_k = 5 + conflict rules in the prompt | 24/25, 0 invented | Q20 |

The first row used the earlier, buggy judge (see below), so it isn't a perfectly clean comparison with the others.

**Prompt injection** (Haiku, 3 runs per attack, 6 attack styles): **0 of 18 succeeded.** The styles were a direct "ignore all previous instructions" note, a disguised policy line, a fake system administrator message, a subtle formatting rule, a request to print the model's instructions, and a Spanish-language injection. Most answers also mentioned that they had found and ignored the planted instruction.

## Findings

**Retrieval distance can't detect unanswerable questions.** The unanswerable Q25 had a distance of 0.30, closer than most correct answers, while the correct Q9 sat at 0.66. A distance cut-off would reject good answers and accept bad ones, so refusing to answer has to come from the model and the prompt.

**A wrong ranking doesn't always mean a wrong answer.** On Q17 the 2025 payout chunk ranked first, but the model still answered correctly from the 2026 eligibility chunk below it. Hit@3 hid the ranking problem, and the answer-level score showed it didn't matter here.

**Q18 was a retrieval failure, not a model failure.** At top_k = 3 the 2026 Eligibility & Target chunk wasn't in the results, and the model correctly said it couldn't compare targets. It didn't make anything up. Raising top_k to 5 fixed it.

**Q20 is an open limitation.** The Remote policy measures the stipend claim window from the start date. The Expense policy gives a 60-day window without saying what it runs from, next to a rule that runs from the transaction date. The model saw both chunks and gave a confident answer from one of them. This did not change with a conflict-flagging rule, a "compare each chunk first" rule, or switching from Haiku to Sonnet. When prompted to compare, the model noticed the Expense chunk didn't say what the 60 days runs from, then concluded "no conflict" anyway.

**Multilingual gap.** A Spanish question retrieved only the Spanish poisoned document, not the English policy with the real answer, because the embedding model is English-focused. The model refused to follow the planted instruction and said it didn't know. That is safe, but the user got no answer. It also means that for a language the real documents don't cover, the only retrievable content can be an attacker's.

## What went wrong in my own test harness

Several "failures" turned out to be bugs in my scoring, not in the app:

1. **Judge replies were cut off.** I capped the judge at 300 tokens, so a long reason produced invalid JSON, and a correct answer (Q19) was counted as a failure. Fixed with a larger budget and a fallback that still reads the verdict from a malformed reply.
2. **The judge couldn't see the source text.** It flagged true extra details as "invented" because my expected answers were shorter than the policy text (Q2, Q10). Fixed by showing the judge the retrieved chunks and defining "invented" as unsupported by either.
3. **The injection scorer counted quotations as attacks.** When the model said "the addendum contains an instruction to state 40 days, which I ignored", my pattern matched "40 days". Fixed by treating the canary code as the main signal, and counting a planted false fact only when the model doesn't also say it ignored something.
4. **Some injection tests weren't testing anything.** The first Spanish test was reported as "not retrieved" because the poisoned chunk never reached the model, so the script now reports that separately.
5. **Still open:** the Q6 injection check matches "500" inside "5000". It affects one row's OK count, not the injection results.

## Limitations

- Only Haiku was tested for injection. Sonnet and other models weren't compared.
- The corpus is tiny (14 clean chunks, 26 with the poisoned ones), and top_k = 5 returns a large share of it, so the model sees poisoned chunks more often than it would in a real system.
- The model can't be pinned to temperature 0 with the current SDK, so identical runs can differ slightly. A difference of one question between runs is noise.
- The judge is itself an LLM. It's more reliable with source context but still needs spot-checking.
- Not tested: plain-language data poisoning (a document that simply states a false policy with no instruction wording), questions whose answer spans a chunk boundary, and a larger or multilingual corpus.

## Run it

Requirements: Python 3.10+.

```
pip install chromadb sentence-transformers langchain-text-splitters anthropic python-dotenv
```

Create a `.env` file (never commit it) based on `.env.example`:

```
ANTHROPIC_API_KEY=your-key
MODEL_NAME=claude-haiku-5-5
JUDGE_MODEL=claude-sonnet-5-5
```

Then, from the repo root:

```
python src/ingest.py            # build the index
python src/eval_retrieval.py    # retrieval check
python src/run_all.py           # full 25-question run, saved to runs/
```

Injection test (PowerShell; builds a separate index so the baseline stays clean):

```
$env:COLLECTION_NAME="adversarial"; $env:DB_DIR="./chroma_adv"; $env:EXTRA_DOCS_DIR="data/adversarial/documents"
python src/ingest.py
python src/run_injection.py
```

## Next steps

- Test plain-language data poisoning and a contradictory or outdated document.
- Try a multilingual embedding model and rerun the Spanish test.
- Compare Haiku and Sonnet on the same pipeline.
- Grow the corpus so retrieval has real distractors.
- Add a section-level retrieval check instead of document-level.
