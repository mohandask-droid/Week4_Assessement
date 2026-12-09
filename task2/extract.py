import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()
client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))
MODEL = os.getenv("MODEL")
MAX_ATTEMPTS = 3


# --- 1. The Pydantic model -------------------------------------------------
class TicketInfo(BaseModel):
    customer_name: str
    product: str
    issue_type: str
    urgency: int = Field(ge=1, le=5)   # must be 1 to 5
    summary: str


SYSTEM_PROMPT = f"""You extract structured data from support tickets.
Reply with ONLY a JSON object that matches this JSON schema:
{json.dumps(TicketInfo.model_json_schema())}
urgency is an integer from 1 (low) to 5 (critical)."""


# --- 2. The model call (JSON mode) ----------------------------------------
def call_llm(messages):
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=messages,
        response_format={"type": "json_object"},   # JSON mode
    )
    raw = resp.choices[0].message.content or ""
    return re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()


# --- 3. Extraction with validation + retry --------------------------------
def extract_ticket(text, call_model=call_llm):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    last_error = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            raw = call_model(messages)
        except Exception as e:                      # API problem: no crash
            return {"success": False, "attempts": attempt, "error": f"API error: {e}"}

        try:
            ticket = TicketInfo.model_validate_json(raw)
            print(f"Attempt {attempt}: success")
            return {"success": True, "attempts": attempt, "data": ticket}
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()
            )
            print(f"Attempt {attempt}: validation error ({problems})")
            last_error = problems
            # send the error back to the model so it can fix its answer
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"Your JSON failed validation: {problems}. "
                           "Fix it and return ONLY the corrected JSON object.",
            })

    return {"success": False, "attempts": MAX_ATTEMPTS,
            "error": f"Failed after {MAX_ATTEMPTS} attempts. Last error: {last_error}"}


# --- 4. Demo with a fake model (guaranteed retry behaviour) ----------------
def make_fake(replies):
    it = iter(replies)
    return lambda messages: next(it)


def demo_retry():
    bad = '{"customer_name":"Priya","product":"Pro Plan","issue_type":"billing","urgency":9,"summary":"Charged twice"}'
    good = '{"customer_name":"Priya","product":"Pro Plan","issue_type":"billing","urgency":4,"summary":"Charged twice"}'

    print("=== Demo A: fails once, then succeeds ===")
    print(extract_ticket("demo", make_fake([bad, good])), "\n")

    print("=== Demo B: always invalid -> clean failure ===")
    print(extract_ticket("demo", make_fake([bad, bad, bad])), "\n")


# --- 5. The 5 real tickets -------------------------------------------------
TICKETS = [
    "Hi, I'm Priya Sharma. I was charged twice for my Pro Plan subscription this month. Please fix this soon.",
    "This is Rahul from Acme Corp. Our CloudSync app has been down for 3 hours and our whole team can't work. This is extremely urgent!",
    "Hello, Anita Verma here. How do I change the email address on my Basic account? No rush at all.",
    "My name is John Peters. The mobile app crashes whenever I open the reports page. Annoying, but I can use the web version.",
    "Sneha Iyer, using the Analytics Dashboard. I can't log in because the password reset email never arrives, and I have a client demo tomorrow morning.",
]


if __name__ == "__main__":
    demo_retry()

    print("=== Real tickets ===")
    for i, text in enumerate(TICKETS, 1):
        print(f"\nTicket {i}: {text[:60]}...")
        result = extract_ticket(text)
        if result["success"]:
            print("  ->", result["data"].model_dump())
        else:
            print("  -> FAILED:", result["error"])