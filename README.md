# Weight Edit Lab

Can an agent improve a small open model by editing its weights directly —
and prove it, edit by edit, against the untouched model?

Weight Edit Lab is a propose → apply → score → keep-or-revert loop over a
small locally-run open model (SmolLM2-135M). Every candidate edit is a
recorded, reversible delta. A frozen evaluator with known answers judges
stock and edited variants under identical conditions: same tasks, greedy
decoding, fixed 8-token budget, exact scoring. An edit is kept only if it
scores strictly above the best score so far. Every attempt — kept or
reverted — is logged, so the rejected edits are part of the result, not
hidden by it.

Built for the Fireworks Ultra-fast Buildathon (Indie track, solo,
Scott Bisset), 14–20 December 2026.

## Why

Fine-tuning changes a model through training data. Weight editing asks a
sharper question: which small, named changes to the weights themselves
make a measurable behaviour better, and which only look plausible? The
lab makes that answer auditable: each edit names its target tensor and
operation, each score comes from the same frozen judge, and each revert
restores the weights bit-for-bit.

## How it works

- `evaluator.py` — the frozen judge: 24 held-out tasks with known answers
  (12 arithmetic, 12 factual completions), greedy decoding, 8-token
  budget. Frozen at build time; changing the task set invalidates every
  recorded baseline.
- `edits.py` — the edit menu: single-layer scaling of attention/MLP
  projections, low-rank deltas, and digit-embedding row scaling. Every
  edit returns a handle that reverts it exactly; the base model is never
  overwritten on disk.
- `loop.py` — the loop: scores stock first, then applies each candidate,
  scores it, keeps it only on a strict improvement, reverts otherwise.
  Writes `attempts.jsonl` (every attempt, streamed as it happens),
  `results.json`, `stock_rows.json` and `final_rows.json`.
- `web.py` — the demo surface: a local page showing the stock score,
  every attempted edit with its target and score, and kept vs reverted,
  refreshing as attempts stream in.

## Results so far

Stock SmolLM2-135M scores **0.458 (11/24)** on the frozen set: it passes
most factual completions and fails most arithmetic, echoing the question
or answering nonsense. That weak-but-measurable arithmetic behaviour is
the edit sweep's target.

The first full sweep (17 Dec 2026, 38 candidate edits: 24 layer scalings,
12 low-rank deltas, 2 digit-embedding row scalings) kept **none**: 29 edits
tied stock at 0.458 and 9 dropped to 0.417 (10/24), so every edit was
reverted and the final score equals stock. That is the result as measured
— coarse whole-tensor edits at this scale do not improve this model on
this judge — with the complete kept/rejected log in `attempts.jsonl` and
the summary in `results.json`. The next lever is finer-grained,
agent-proposed edits, not a friendlier judge.

## Run it

```
python3 -m venv lab-venv
./lab-venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
./lab-venv/bin/pip install transformers
cd lab && ../lab-venv/bin/python loop.py    # the sweep
cd lab && ../lab-venv/bin/python web.py     # the demo page
```

CPU only, fp32. One evaluation of the 24-task set takes roughly half a
minute on a shared vCPU; timings in the attempt log are CPU timings.

## Prior work and disclosure

The idea grows out of Scott Bisset's earlier hand-set weight ladder
(XOR, XOR/XNOR/AND/NAND and a full adder built by setting weights
directly, all exact) — that is prior work and the origin of this entry;
the Lab itself (evaluator, edit menu, loop, demo page) was built fresh
during the buildathon week. Material AI assistance was used in building
it, as the rules require disclosing.

## Nexus

<!-- Fill in once Nexus access is active: coding agent used, Nexus model
option chosen, and how Nexus-served models proposed edits / did build
work. Do not submit with this placeholder. -->

## Limitations

- One small model, one 24-task frozen set: a kept edit proves improvement
  on this judge, not general capability.
- Edits are coarse (whole-tensor scaling, low-rank deltas); the menu is
  deliberately small so every attempt is interpretable.
- Scores move in steps of one task (1/24); near-ties are reported as
  reverts, not wins.
