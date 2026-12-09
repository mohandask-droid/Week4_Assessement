import os
import re

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))
MODEL = os.getenv("MODEL")
TOP_K = 3

_collection = chromadb.PersistentClient(path="chroma_db").get_collection(
    "manual", embedding_function=embedding_functions.DefaultEmbeddingFunction()
)

RAG_PROMPT = """You are an HR-policy assistant.
Answer ONLY using the context provided below.
If the question uses different wording from the document (for example "annual leave" when the document says "casual leave" or "earned leave"), answer from the closest matching policy and name that policy.
If the answer is not stated in the context, reply exactly: I don't know.
Do not use outside knowledge. Do not guess. Keep the answer short and factual."""

def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def is_unknown(answer):
    a = answer.lower().replace("\u2019", "'")
    return "don't know" in a or "do not know" in a


def retrieve(question, k=TOP_K):
    res = _collection.query(query_texts=[question], n_results=k)
    return list(zip(res["documents"][0], res["metadatas"][0]))


def ask_manual(question):
    chunks = retrieve(question)
    context = "\n\n".join(f"[Page {m['page']}]\n{d}" for d, m in chunks)
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": RAG_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    answer = strip_think(resp.choices[0].message.content)
    if is_unknown(answer):
        return {"answer": "I don't know.", "sources": []}
    pages = sorted({m["page"] for _, m in chunks})
    return {"answer": answer, "sources": [{"page": p} for p in pages]}