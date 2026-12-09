"""Settings in one place so every run is repeatable."""
import os

DOCS_DIR = "data/documents"
TESTS_FILE = "data/tests/test_questions.csv"
RUNS_DIR = "runs"

TOP_K = 3            # chunks retrieved per question
TEMPERATURE = 0      # keep at 0 so score changes mean something
MODEL_NAME = os.getenv("MODEL_NAME", "")
