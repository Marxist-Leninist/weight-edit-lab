"""Weight Edit Lab loop: propose -> apply -> score -> keep or revert.

An edit is kept only when the frozen evaluator scores the edited model
strictly above the best score so far (by at least one task). Every attempt,
kept or rejected, is appended to attempts.jsonl with its score and timing.
Kept edits accumulate; rejected edits are reverted bit-for-bit.
"""
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import edits as E
import evaluator as EV

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"


def main():
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)

    stock_score, stock_rows, per = EV.evaluate(model, tok)
    print(f"stock score {stock_score:.3f} ({per:.2f}s/task)", flush=True)

    best = stock_score
    kept = []
    attempts = []
    open("attempts.jsonl", "w").close()  # stream attempts as they happen
    for i, spec in enumerate(E.candidate_edits(model, tok)):
        handle = E.apply_edit(model, spec)
        t0 = time.perf_counter()
        score, _, per = EV.evaluate(model, tok)
        dt = time.perf_counter() - t0
        keep = score > best
        row = {"i": i, "spec": spec, "score": score, "kept": keep,
               "eval_seconds": round(dt, 2), "sec_per_task": round(per, 3)}
        attempts.append(row)
        with open("attempts.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{i}] {spec['kind']} {spec['param']} -> {score:.3f} "
              f"{'KEPT' if keep else 'reverted'}", flush=True)
        if keep:
            best = score
            kept.append(spec)
        else:
            handle.revert(model)

    final_score, final_rows, _ = EV.evaluate(model, tok)
    summary = {
        "model": MODEL_ID,
        "stock_score": stock_score,
        "final_score": final_score,
        "kept_edits": kept,
        "n_attempts": len(attempts),
        "n_kept": len(kept),
        "hardware": "Muse VM CPU (shared vCPU), torch fp32",
    }
    with open("results.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open("attempts.jsonl", "w") as f:
        for a in attempts:
            f.write(json.dumps(a) + "\n")
    with open("stock_rows.json", "w") as f:
        json.dump(stock_rows, f, indent=2)
    with open("final_rows.json", "w") as f:
        json.dump(final_rows, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
