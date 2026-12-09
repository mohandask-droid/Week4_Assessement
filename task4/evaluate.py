import json

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)
data = json.load(open("questions.json", encoding="utf-8"))
rows = []

for q in data["answerable"]:
    r = client.post("/ask", json={"question": q["question"]}).json()
    pages = [s["page"] for s in r["sources"]]
    unknown = "don't know" in r["answer"].lower()
    if q["expected_page"] not in pages and not unknown:
        status = "CHECK: expected page NOT retrieved (retrieval failure?)"
    elif unknown and q["expected_page"] not in pages:
        status = "FAIL: retrieval failure (refused, page not retrieved)"
    elif unknown:
        status = "FAIL: generation failure (page retrieved but refused)"
    else:
        status = "OK - read the answer and confirm it is correct"
    rows.append(("answerable", q["question"], q["expected_page"], r["answer"], pages, status))

for q in data["unanswerable"]:
    r = client.post("/ask", json={"question": q["question"]}).json()
    unknown = "don't know" in r["answer"].lower()
    status = "PASS" if unknown else "FAIL: generation failure (hallucinated an answer)"
    rows.append(("unanswerable", q["question"], "-", r["answer"], r["sources"], status))

with open("results.md", "w", encoding="utf-8") as f:
    f.write("| Type | Question | Expected page | Answer | Sources | Status |\n|---|---|---|---|---|---|\n")
    for t, qu, ep, ans, src, st in rows:
        f.write(f"| {t} | {qu} | {ep} | {ans.replace(chr(10), ' ')} | {src} | {st} |\n")
        print(f"[{t}] {qu}\n   answer: {ans[:120]}\n   sources: {src}\n   -> {st}\n")