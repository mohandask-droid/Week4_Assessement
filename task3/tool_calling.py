import json
import os
import re
import sqlite3

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))
MODEL = os.getenv("MODEL")
DB_PATH = "orders.db"
MAX_ROUNDS = 5

# --- Data: mock CRM (dictionary) and SQLite orders table -------------------
CUSTOMERS = {
    1: {"customer_id": 1, "name": "Asha Rao", "plan": "Basic"},
    2: {"customer_id": 2, "name": "Rahul Mehta", "plan": "Premium"},
    3: {"customer_id": 3, "name": "Sneha Iyer", "plan": "Standard"},
}


def setup_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS orders ("
        "order_id INTEGER PRIMARY KEY, customer_id INTEGER, "
        "status TEXT, expected_delivery TEXT)"
    )
    conn.executemany(
        "INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?)",
        [
            (1041, 1, "delivered", "2026-12-01"),
            (1042, 2, "out for delivery", "2026-12-09"),
            (1043, 3, "processing", "2026-12-12"),
        ],
    )
    conn.commit()
    conn.close()


# --- The two tools ---------------------------------------------------------
def get_customer(customer_id):
    try:
        customer = CUSTOMERS.get(int(customer_id))
    except (TypeError, ValueError):
        return {"error": f"Invalid customer id: {customer_id}"}
    if customer is None:
        return {"error": f"Customer {customer_id} not found"}
    return customer


def get_order_status(order_id):
    try:
        order_id = int(order_id)
    except (TypeError, ValueError):
        return {"error": f"Invalid order id: {order_id}"}
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT order_id, customer_id, status, expected_delivery "
        "FROM orders WHERE order_id = ?",   # parameterised query
        (order_id,),
    ).fetchone()
    conn.close()
    if row is None:
        return {"error": f"Order {order_id} not found"}
    return {"order_id": row[0], "customer_id": row[1],
            "status": row[2], "expected_delivery": row[3]}


TOOL_FUNCTIONS = {"get_customer": get_customer, "get_order_status": get_order_status}

# --- Tool schemas the model sees ------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": "Look up a customer (name and plan) by customer id.",
            "parameters": {
                "type": "object",
                "properties": {"customer_id": {"type": "integer", "description": "The customer id"}},
                "required": ["customer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Get the delivery status of an order by order id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "integer", "description": "The order id"}},
                "required": ["order_id"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are a support assistant. Use the tools to look up customers and orders. "
    "Never guess data. If a tool returns an error, tell the user plainly that it was not found."
)


# --- Safe tool execution: never crashes -----------------------------------
def run_tool(name, raw_args):
    if name not in TOOL_FUNCTIONS:
        return {"error": f"Unknown tool '{name}'. Available tools: {list(TOOL_FUNCTIONS)}"}
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError:
        return {"error": "Tool arguments were not valid JSON"}
    try:
        return TOOL_FUNCTIONS[name](**args)
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}"}
    except Exception as e:
        return {"error": f"{name} failed: {e}"}


# --- The conversation loop -------------------------------------------------
def chat(question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    used = []
    for _ in range(MAX_ROUNDS):
        resp = client.chat.completions.create(
            model=MODEL, temperature=0, messages=messages, tools=TOOLS
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:                       # model is done
            answer = re.sub(r"<think>.*?</think>", "", msg.content or "", flags=re.DOTALL)
            return answer.strip(), used
        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            name = call.function.name
            try:
                shown = ", ".join(str(v) for v in json.loads(call.function.arguments or "{}").values())
            except (json.JSONDecodeError, AttributeError):
                shown = "?"
            used.append(f"Tool: {name}({shown})")
            result = run_tool(name, call.function.arguments)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result),
            })
    return "Stopped: too many tool rounds.", used


def ask(question):
    print(f"\nQuestion: {question}")
    try:
        answer, used = chat(question)
    except Exception as e:                            # API failure: no crash
        print(f"Error: {e}")
        return
    print(" | ".join(used) if used else "Tool: (none)")
    print(f"Answer: {answer}")


if __name__ == "__main__":
    setup_db()

    print("=== Test 1: two tool calls in one question ===")
    ask("Which plan is customer 2 on and where is order 1042?")

    print("\n=== Test 2: unknown ids ===")
    ask("Which plan is customer 99 on?")
    ask("Where is order 9999?")

    print("\n=== Test 3: non-existent tool name (called directly) ===")
    print(run_tool("delete_customer", '{"customer_id": 1}'))
    print(run_tool("get_customer", '{"wrong_arg": 1}'))