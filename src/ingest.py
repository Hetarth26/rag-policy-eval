"""Step 2a: load the documents and split them into chunks.

Plan: split by '##' heading so each rule stays with its context.
Each chunk should carry: text, source document name, heading.
"""

def load_documents(docs_dir):
    raise NotImplementedError

def chunk_document(doc):
    raise NotImplementedError
