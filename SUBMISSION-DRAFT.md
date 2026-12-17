# Weight Edit Lab — HackerSquad submission draft

Due Mon 21 Dec 2026, 07:59 UTC. Submissions open Fri 18 Dec.
Draft prepared 17 Dec; bracketed items are the only gaps.

## Project overview

**Intended user:** anyone experimenting with small open models who wants
to know whether a direct weight edit actually helps, with evidence
instead of vibes.

**Problem:** Agents can propose endless plausible tweaks to a model's
weights, but without a frozen judge and a complete attempt log there is
no way to tell a real improvement from cherry-picking.

**Approach:** Weight Edit Lab runs a propose → apply → score →
keep-or-revert loop over SmolLM2-135M running locally. A frozen evaluator
(24 held-out tasks with known answers, greedy decoding, fixed 8-token
budget, exact scoring) judges the untouched model and every edited
variant identically. Edits are recorded reversible deltas — layer
scaling, low-rank deltas, digit-embedding row scaling — kept only on a
strict score improvement and reverted bit-for-bit otherwise. Every
attempt, kept or rejected, is logged and shown live on the demo page.

Stock baseline: 0.458 (11/24) — strong on factual completions, weak on
arithmetic. First full sweep, 17 Dec: 38 candidate edits, none kept —
29 tied stock, 9 scored lower, all reverted bit-for-bit, final score
0.458. The entry reports that negative result with its complete
rejection log; the lab's value is that the answer is measured and
auditable either way.

## Builder / track

- Builder: Scott Bisset, solo
- Track: Indie
- Coding agent: [name the agent harness used with Nexus]
- Nexus model option: [Nexus Auto / open-weight-only — Scott's call]

## Prior work and AI disclosure

Prior work: Scott's hand-set weight ladder (logic gates and a full adder
built by setting weights directly) is the origin of the idea and is
credited as such. The Lab — evaluator, edit menu, loop, demo page — was
built fresh during the buildathon week with material AI assistance,
disclosed here as required.

## Demo video (four required parts)

1. The problem: plausible weight edits, no proof.
2. Walkthrough: the loop, the frozen evaluator, how Nexus was used with
   the coding agent and which model option.
3. A real on-screen run: stock score, attempts streaming in, kept vs
   reverted on the demo page.
4. "My favorite feature about Fireworks Nexus is…" finished with a real
   example from the build. [Scott's line to finish.]

## Private Nexus usage proof

- [ ] Redacted Nexus dashboard screenshot (models used, usage/spend in
      the build window, estimated savings)
- [ ] Short note connecting the Nexus activity to this project

## Still blocking

- Nexus access: promo/activation email had not arrived at last check
  (17 Dec). Verified Nexus use is required for prize eligibility, so
  this is the critical path, ahead of polish.
- Public GitHub repo: README drafted in `lab/README.md`; repo creation
  and push still to do.
- Demo video: after the loop result is final.
