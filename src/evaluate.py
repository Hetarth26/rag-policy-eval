"""Steps 3-4: score retrieval and answers against data/tests/test_questions.csv.

Retrieval check: did the chunk from the expected source doc come back in top-k?
Answer check: correct? grounded in the chunks? 'don't know' on unanswerable ones?
"""

def score_retrieval(test_row, retrieved_chunks):
    raise NotImplementedError

def score_answer(test_row, answer_text, retrieved_chunks):
    raise NotImplementedError
