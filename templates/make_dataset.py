#!/usr/bin/env python3
"""Validate / split a messages JSONL dataset. By Shiboshree Roy.
  ai validate train.jsonl val.jsonl
  python templates/make_dataset.py --split all.jsonl --val-ratio 0.08
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


def load(path):
    rows, bad = [], 0
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            msgs = r["messages"]
            assert msgs[-1]["role"] == "assistant" and msgs[-1]["content"].strip()
            assert any(m["role"] == "user" and m["content"].strip() for m in msgs)
            rows.append(r)
        except Exception as e:
            bad += 1
            print(f"  BAD line {i}: {e}")
    return rows, bad


def key(r):
    return hashlib.sha1(json.dumps(r["messages"], ensure_ascii=False).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--split", default="", help="one JSONL -> train.jsonl + val.jsonl")
    ap.add_argument("--val-ratio", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.split:
        rows, bad = load(a.split)
        seen, uniq = set(), []
        for r in rows:
            if key(r) not in seen:
                seen.add(key(r)); uniq.append(r)
        random.Random(a.seed).shuffle(uniq)
        n_val = max(1, int(len(uniq) * a.val_ratio))
        Path("val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in uniq[:n_val]) + "\n", encoding="utf-8")
        Path("train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in uniq[n_val:]) + "\n", encoding="utf-8")
        print(f"Split done: train={len(uniq)-n_val} val={n_val} duplicates={len(rows)-len(uniq)} bad={bad}")
        return
    sets = []
    for f in a.files:
        rows, bad = load(f)
        print(f"{f}: {len(rows)} rows, bad={bad}, categories={dict(Counter(r.get('category') for r in rows))}")
        sets.append({key(r) for r in rows})
    if len(sets) == 2:
        leak = sets[0] & sets[1]
        print(f"Train/val leakage: {len(leak)} duplicate rows {'FAIL' if leak else 'OK'}")


if __name__ == "__main__":
    main()
