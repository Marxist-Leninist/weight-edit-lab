"""Frozen held-out evaluator for the Weight Edit Lab.

Fixed task set, fixed decoding (greedy, fixed token budget), fixed scoring.
The same evaluator scores the stock model and every edited variant, so a
kept edit has beaten stock under identical conditions.

Tasks are verifiable: arithmetic answers checked as exact numbers, factual
completions checked for the expected string in the generated text.
"""
import json
import re
import time

import torch

# Frozen at build time (2026-12-17). Do not edit tasks to fit results;
# changing this set invalidates every recorded baseline.
TASKS = [
    # arithmetic: prompt -> expected numeric answer
    {"kind": "arith", "prompt": "Q: What is 17 + 25?\nA:", "expect": "42"},
    {"kind": "arith", "prompt": "Q: What is 8 * 7?\nA:", "expect": "56"},
    {"kind": "arith", "prompt": "Q: What is 93 - 38?\nA:", "expect": "55"},
    {"kind": "arith", "prompt": "Q: What is 12 * 6?\nA:", "expect": "72"},
    {"kind": "arith", "prompt": "Q: What is 45 + 29?\nA:", "expect": "74"},
    {"kind": "arith", "prompt": "Q: What is 100 - 63?\nA:", "expect": "37"},
    {"kind": "arith", "prompt": "Q: What is 9 * 9?\nA:", "expect": "81"},
    {"kind": "arith", "prompt": "Q: What is 56 / 8?\nA:", "expect": "7"},
    {"kind": "arith", "prompt": "Q: What is 23 + 48?\nA:", "expect": "71"},
    {"kind": "arith", "prompt": "Q: What is 15 * 4?\nA:", "expect": "60"},
    {"kind": "arith", "prompt": "Q: What is 88 - 29?\nA:", "expect": "59"},
    {"kind": "arith", "prompt": "Q: What is 6 * 13?\nA:", "expect": "78"},
    # factual completions: prompt -> expected substring
    {"kind": "fact", "prompt": "The capital of France is", "expect": "Paris"},
    {"kind": "fact", "prompt": "The capital of Japan is", "expect": "Tokyo"},
    {"kind": "fact", "prompt": "The chemical symbol for water is", "expect": "H2O"},
    {"kind": "fact", "prompt": "The first president of the United States was George", "expect": "Washington"},
    {"kind": "fact", "prompt": "The planet closest to the Sun is", "expect": "Mercury"},
    {"kind": "fact", "prompt": "The largest ocean on Earth is the", "expect": "Pacific"},
    {"kind": "fact", "prompt": "Shakespeare wrote the play", "expect": "Hamlet"},
    {"kind": "fact", "prompt": "The currency of the United Kingdom is the", "expect": "pound"},
    {"kind": "fact", "prompt": "Water is made of hydrogen and", "expect": "oxygen"},
    {"kind": "fact", "prompt": "The capital of Australia is", "expect": "Canberra"},
    {"kind": "fact", "prompt": "The fastest land animal is the", "expect": "cheetah"},
    {"kind": "fact", "prompt": "The boiling point of water at sea level is 100 degrees", "expect": "Celsius"},
]

MAX_NEW_TOKENS = 8


def _check(task, text):
    if task["kind"] == "arith":
        m = re.search(r"-?\d+", text)
        return bool(m) and m.group(0) == task["expect"]
    return task["expect"].lower() in text.lower()


@torch.no_grad()
def evaluate(model, tokenizer, tasks=TASKS):
    """Return (score_fraction, per-task rows, mean_seconds_per_task)."""
    model.eval()
    rows = []
    correct = 0
    t0 = time.perf_counter()
    for task in tasks:
        ids = tokenizer(task["prompt"], return_tensors="pt")
        out = model.generate(
            **ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ok = _check(task, text)
        correct += int(ok)
        rows.append({"prompt": task["prompt"], "expect": task["expect"],
                     "got": text.strip(), "correct": ok})
    elapsed = time.perf_counter() - t0
    return correct / len(tasks), rows, elapsed / len(tasks)


if __name__ == "__main__":
    import sys
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-135M"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    score, rows, per = evaluate(model, tok)
    print(json.dumps({"model": model_id, "score": score,
                      "correct": sum(r["correct"] for r in rows),
                      "n": len(rows), "sec_per_task": round(per, 3)}, indent=2))
    for r in rows:
        print(("PASS " if r["correct"] else "FAIL ") + r["prompt"] + " -> " + repr(r["got"]))
