import json
import sqlite3

import rag

DB_PATH = "orders.db"

CUSTOMERS = {
    1: {"customer_id": 1, "name": "Asha Rao", "plan": "Basic"},
    2: {"customer_id": 2, "name": "Rahul Mehta", "plan": "Premium"},
    3: {"customer_id": 3, "name": "Sneha Iyer", "plan": "Standard"},
}


def setup_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS orders (order_id INTEGER PRIMARY KEY, "
        "customer_id INTEGER, status TEXT, expected_delivery TEXT)"
    )
    conn.executemany(
        "INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?)",
        [(1041, 1, "delivered", "2026-12-01"),
         (1042, 2, "out for delivery", "2026-12-09"),
         (1043, 3, "processing", "2026-12-12")],
    )
    conn.commit()
    conn.close()


def get_customer(customer_id):
    try:
        customer = CUSTOMERS.get(int(customer_id))
    except (TypeError, ValueError):
        return {"error": f"Invalid customer id: {customer_id}"}
    return customer or {"error": f"Customer {customer_id} not found"}


def get_order_status(order_id):
    try:
        order_id = int(order_id)
    except (TypeError, ValueError):
        return {"error": f"Invalid order id: {order_id}"}
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT order_id, customer_id, status, expected_delivery FROM orders WHERE order_id = ?",
        (order_id,),
    ).fetchone()
    conn.close()
    if row is None:
        return {"error": f"Order {order_id} not found"}
    return {"order_id": row[0], "customer_id": row[1], "status": row[2], "expected_delivery": row[3]}


def search_manual(question):
    return rag.ask_manual(question)


TOOL_FUNCTIONS = {
    "get_customer": get_customer,
    "get_order_status": get_order_status,
    "search_manual": search_manual,
}


def _tool(name, description, prop, prop_type, prop_desc):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object",
                       "properties": {prop: {"type": prop_type, "description": prop_desc}},
                       "required": [prop]}}}


TOOLS = [
    _tool("get_customer", "Look up a customer (name and plan) by customer id.",
          "customer_id", "integer", "The customer id"),
    _tool("get_order_status", "Get the delivery status of an order by order id.",
          "order_id", "integer", "The order id"),
    _tool("search_manual", "Search the product manual to answer questions about the product "
          "(features, setup, specifications, troubleshooting).",
          "question", "string", "The question to look up in the manual"),
]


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