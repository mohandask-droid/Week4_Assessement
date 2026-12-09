import json
import os
import re
import string
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))
MODEL = os.getenv("MODEL")


def load_prompt(version):
    with open(f"prompts/classifier_{version}.txt", encoding="utf-8") as f:
        return f.read().strip()


def load_golden(path="golden.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clean(reply):
    # remove <think> blocks (some models add them), then punctuation and case
    reply = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.DOTALL)
    return reply.strip().strip(string.punctuation + " \n").lower()


def run_eval(version):
    system_prompt = load_prompt(version)
    golden = load_golden()
    correct = 0
    print(f"\n--- Prompt {version} ---")
    for i, item in enumerate(golden, 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": item["ticket"]},
                ],
            )
            raw = resp.choices[0].message.content
        except Exception as e:
            raw = f"ERROR: {e}"
        ok = clean(raw) == item["category"].lower()   # strict exact match
        correct += ok
        print(f"{i:>2}. {'PASS' if ok else 'FAIL'}  expected={item['category']:<10} got={raw!r:.60}")
    total = len(golden)
    pct = int(correct / total * 100)
    print(f"Accuracy {version}: {correct}/{total} ({pct}%)")
    return correct, total, pct


if __name__ == "__main__":
    versions = sys.argv[1:] or ["v1", "v2"]
    results = {v: run_eval(v) for v in versions}
    print("\n" + " | ".join(f"{v}: {c}/{t} ({p}%)" for v, (c, t, p) in results.items()))