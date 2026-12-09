import sys

import rag

question = " ".join(sys.argv[1:])
print(f"Question: {question}\n")
for doc, meta in rag.retrieve(question):
    print(f"--- page {meta['page']} ---")
    print(doc[:400])
    print()