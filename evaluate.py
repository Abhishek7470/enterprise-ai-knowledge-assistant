"""Evaluate the assistant on the questions in tests.csv.

tests.csv columns: question, file, keyword
- file: the PDF that contains the answer (leave empty if the answer is NOT in the documents)
- keyword: text the answer must contain; use | for alternatives, e.g. 30 days|thirty days
"""
import csv
import re

import ollama

from vector_store import VectorStore

MODEL_NAME = "llama3.2:3b"

# Keep this the same as the prompt in api.py
PROMPT = (
    "You are a company assistant. Read the context and answer the question "
    "in one or two sentences. If the context does not contain the answer, "
    "say the documents do not mention it.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)
REFUSAL = re.compile(r"(not|n't) (mention|contain|specif|provide|state|include)", re.I)

with open("tests.csv", newline="", encoding="utf-8-sig") as f:
    tests = list(csv.DictReader(f))
answerable = [t for t in tests if t["file"].strip()]
unanswerable = [t for t in tests if not t["file"].strip()]

store = VectorStore()
store.sync("data")


def has_keyword(reply, keyword):
    """True if any |-separated alternative appears. Numbers must not sit inside longer
    numbers, so a keyword of 5000 does not match 25000."""
    text = reply.replace(",", "")
    for k in keyword.split("|"):
        k = k.strip()
        pattern = re.escape(k)
        if k[:1].isdigit():
            pattern = r"(?<!\d)" + pattern
        if k[-1:].isdigit():
            pattern += r"(?!\d)"
        if re.search(pattern, text, re.I):
            return True
    return False


print(f"{len(answerable)} answerable and {len(unanswerable)} unanswerable questions\n")
print("Retrieval (does the right file come back, and does the retrieved text hold the answer?)")
for mode in ("vector", "hybrid"):
    top1 = top4 = ctx = 0
    for t in answerable:
        hits = store.search(t["question"], mode=mode)
        files = [h["file"] for h in hits]
        top1 += files[:1] == [t["file"]]
        top4 += t["file"] in files
        ctx += has_keyword(" ".join(h["text"] for h in hits), t["keyword"])
    n = len(answerable)
    print(f"  {mode:7} right file top-1: {top1}/{n}   keyword inside top-4 chunks: {ctx}/{n}")

print("\nAnswers (hybrid search + reranking)")
rows, correct_answers, correct_refusals = [], 0, 0
for number, t in enumerate(tests, start=1):
    hits = store.search(t["question"])
    context = "\n\n".join(f"[{h['file']}, page {h['page']}]\n{h['text']}" for h in hits)
    reply = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": PROMPT.format(context=context, question=t["question"])}],
        options={"temperature": 0},
    )["message"]["content"]

    refused = bool(REFUSAL.search(reply))
    in_ctx = ""
    tag = ""
    if t["file"].strip():
        ok = not refused and has_keyword(reply, t["keyword"])
        correct_answers += ok
        in_ctx = has_keyword(context, t["keyword"])
        if not ok:
            tag = " [retrieval miss]" if not in_ctx else " [answer was in the text: model or keyword problem]"
    else:
        ok = refused
        correct_refusals += ok
    rows.append([t["question"], t["file"], t["keyword"], ok, in_ctx, reply])
    print(f"{number:3}. {'PASS' if ok else 'FAIL'}  {t['question']}{tag}")

with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["question", "file", "keyword", "correct", "keyword_in_context", "answer"])
    writer.writerows(rows)

print(f"\nAnswer accuracy:  {correct_answers}/{len(answerable)}")
print(f"Correct refusals: {correct_refusals}/{len(unanswerable)}")
print("Details saved in eval_results.csv. Read every FAIL before trusting the score.")
