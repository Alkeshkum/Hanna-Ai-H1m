"""Combine Hanna's training data for H1m:
    hanna_train_v2.jsonl  (personality, identity, style)   -> used twice, so 3000 teacher answers don't drown it
    hanna_distill.jsonl   (gpt-oss teacher answers)
 -> hanna_h1m.jsonl  (shuffled, duplicates and broken rows removed)

Run in C:\\Hanna Ai:   python build_h1m.py
"""
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, "hanna_train_v2.jsonl")
DISTILL = os.path.join(HERE, "hanna_distill.jsonl")
OUT = os.path.join(HERE, "hanna_h1m.jsonl")
V2_REPEAT = 2


def load(path):
    if not os.path.exists(path):
        raise SystemExit(f"Missing {os.path.basename(path)} - put it in {HERE}")
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                msgs = r["messages"]
                assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "assistant"
                assert all(m.get("content", "").strip() for m in msgs)
                rows.append({"messages": msgs})
            except Exception:
                bad += 1
    return rows, bad


def key(r):
    users = [m["content"].split("\n\n[Context")[0] for m in r["messages"] if m["role"] == "user"]
    return re.sub(r"[^a-z0-9 ]", "", " | ".join(users).lower())


v2, bad_v2 = load(V2)
distill, bad_d = load(DISTILL)

system = v2[0]["messages"][0]["content"]
for r in distill:                                  # make sure every row uses Hanna's current prompt
    r["messages"][0]["content"] = system

seen, unique_distill = set(), []
for r in distill:
    k = key(r)
    if k not in seen:
        seen.add(k)
        unique_distill.append(r)

rows = v2 * V2_REPEAT + unique_distill
random.seed(7)
random.shuffle(rows)
with open(OUT, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

words = [len(r["messages"][-1]["content"].split()) for r in unique_distill]
print(f"v2 personality : {len(v2)} rows x{V2_REPEAT}  (broken skipped: {bad_v2})")
print(f"teacher answers: {len(unique_distill)} rows  (duplicates removed: {len(distill) - len(unique_distill)}, broken skipped: {bad_d})")
print(f"answer length  : average {sum(words) / max(len(words), 1):.0f} words, longest {max(words, default=0)}")
print(f"\nWrote {len(rows)} examples to {OUT}  ({os.path.getsize(OUT) / 1e6:.1f} MB)")
print("Next: upload hanna_h1m.jsonl to Kaggle as a dataset and run hanna_h1m_kaggle.ipynb")
