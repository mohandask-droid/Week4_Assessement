import string

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import rag
import tools

app = FastAPI(title="RAG Assistant API")
tools.setup_db()

with open("prompts/classifier_v2.txt", encoding="utf-8") as f:
    CLASSIFY_PROMPT = f.read().strip()
CATEGORIES = ["Billing", "Technical", "Account"]

CHAT_PROMPT = (
    "You are a support assistant. Use search_manual for questions about the product manual, "
    "and get_customer / get_order_status for customer and order questions. "
    "You may use several tools in one answer. Never guess: use only what the tools return. "
    "If a tool says it doesn't know or returns an error, say so plainly."
)


class AskRequest(BaseModel):
    question: str


class ClassifyRequest(BaseModel):
    ticket: str


class ChatRequest(BaseModel):
    message: str


@app.post("/ask")
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="question must not be empty")
    try:
        return rag.ask_manual(req.question)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM or vector store error: {e}")


@app.post("/classify")
def classify(req: ClassifyRequest):
    try:
        resp = rag.client.chat.completions.create(
            model=rag.MODEL, temperature=0,
            messages=[{"role": "system", "content": CLASSIFY_PROMPT},
                      {"role": "user", "content": req.ticket}],
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM error: {e}")
    raw = rag.strip_think(resp.choices[0].message.content)
    cleaned = raw.strip().strip(string.punctuation + " \n").lower()
    label = next((c for c in CATEGORIES if c.lower() == cleaned), "Unknown")
    return {"category": label}


@app.post("/chat")
def chat(req: ChatRequest):
    messages = [{"role": "system", "content": CHAT_PROMPT},
                {"role": "user", "content": req.message}]
    used, sources = [], []
    try:
        for _ in range(5):
            resp = rag.client.chat.completions.create(
                model=rag.MODEL, temperature=0, messages=messages, tools=tools.TOOLS
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return {"answer": rag.strip_think(msg.content),
                        "tools_used": used, "sources": sources}
            messages.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                result = tools.run_tool(call.function.name, call.function.arguments)
                used.append(call.function.name)
                if isinstance(result, dict):
                    for s in result.get("sources", []):
                        if s not in sources:
                            sources.append(s)
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": str(result)})
        return {"answer": "Stopped: too many tool rounds.", "tools_used": used, "sources": sources}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Chat error: {e}")