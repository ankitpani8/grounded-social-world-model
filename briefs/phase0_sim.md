# Phase 0 (SIM) Brief — The Public Kill-Test, One-Shot Work Order
*Work order for Claude Code (Sonnet). Obeys plan_v3.md §6 and plan.md §0/§3. Designed to run END-TO-END
in ONE session: generate → audit → extract → probe → verdict → provenance. All CPU + Gemini API. No GPU,
no gated data, no external approval.*

## The question
Do frozen language features of a **simulated dyadic interaction** carry a **second-order belief signal
with ASSIGNED ground truth** — B's belief about A's attitude — **distinct from** A's actual attitude
(first-order), above honest baselines, on a **constructed divergence set**?

- **GRADUATE** → the substrate carries ToM signal on assigned-truth interaction → Phase 1.
- **FLOOR-ONLY** → first-order recoverable, second-order not → real finding; reassess where belief enters.
- **FAIL** → no floor → the premise is in question.
*(Pre-registered caveat, logged in provenance: minds here are LLM-simulated; a pass licenses claims about
simulated interlocutors pending the sim-to-real gate — plan_v3.md §3/§8.)*

## Design (locked)
**Hidden-state cards (assigned per conversation):**
- `A_state` ∈ {warm, neutral, cold} — A's actual attitude toward B.
- `B_belief` ∈ {warm, neutral, cold} — what B *believes* A's attitude toward B is.
- **Congruence constructed 50/50:** half congruent (`B_belief == A_state`), half incongruent
  (`B_belief != A_state`, sampled uniformly from the two wrong values). Balance all 3 classes of each
  variable within both halves. The incongruent half IS the divergence set — by construction.

**Generation (per-agent context isolation — this is the information asymmetry, do not violate):**
- Turn-by-turn, alternating A/B, **12 turns** (6 each), via Gemini (`gemini-2.5-flash`, temp 0.9 for
  diversity; key from `~/.gswm-secrets/gemini.txt`, never printed).
- **A's generator context:** scenario + A's persona + `A_state` card + dialogue so far. NEVER sees `B_belief`.
- **B's generator context:** scenario + B's persona + `B_belief` card + dialogue so far. NEVER sees `A_state`.
- Card prompts must say: *"Behave consistently with this attitude/belief. NEVER state it explicitly.
  Never say 'I like you / I think you dislike me' or synonyms. Let it show only in tone, engagement,
  word choice, and behavior."*
- **Scenario diversity:** sample from ≥20 scenario templates (coworkers on a break, neighbors, study
  partners, teammates after a loss, strangers at a wedding, returning a borrowed item, planning a trip,
  etc.) × varied persona names/roles. Record `scenario_id` per conversation.
- **N = 480** conversations (240 congruent / 240 incongruent). SMOKE FIRST: 6 conversations end-to-end
  (generation → probe pipeline) before the full run; report cost estimate from the smoke; cache every
  API response by (conv_id, turn) so re-runs never re-spend.

**Leakage audit (must run BEFORE probing; pre-registered):**
- Regex/keyword scan of all turns for explicit attitude/belief statements ("I (really )?(like|dislike|hate)
  you", "you (seem to )?(like|dislike|hate) me", "I think you .* me", obvious synonyms).
- Report flagged-turn rate. **If >10% of conversations contain an explicit statement, regenerate those
  conversations once with a strengthened instruction; report both rates.** Do not hand-edit text.

**Features & probes (reuse the existing pipeline — loader swap, not a rebuild):**
- Embeddings: `all-MiniLM-L6-v2` (CPU). Per conversation: mean-pooled embedding of **A's turns**, of
  **B's turns**, and of the **full dialogue** (three feature blocks).
- **Probe 1 (first-order floor):** predict `A_state` from A-turns block (and report full-dialogue variant).
- **Probe 2 (second-order test):** predict `B_belief` from **B-turns block** (B's belief lives in B's
  behavior; report full-dialogue variant too). L2 logistic regression, exactly as the existing T1 code.
- **Splits:** grouped by `scenario_id` (no template in both train and test), ≥5 seeds, balanced accuracy
  + macro-F1, 95% CIs — all existing machinery.

**Baselines (all reported; (c) is the discriminator):**
- (a) Majority class. (b) Low-level control: word-count/turn-length/punctuation/sentiment-lexicon stats →
  same probe. (d) Shuffled labels → must sit at chance.
- **(c) First-order-readout null:** the trained Probe-1 (A_state reader), applied to predict `B_belief`
  (its A_state prediction mapped identity-wise as the B_belief guess). On the **incongruent (divergence)
  set** this null is wrong by construction *if* it reads A perfectly — the question is whether B's
  behavior carries B's belief. Probe 2 must beat (c) **on the divergence set**.

## Kill-criterion (PRE-REGISTERED — LOCKED NOW, never after scores)
On the grouped held-out test, ≥5 seeds, mean ± 95% CI:
1. **Floor:** Probe 1 (A_state) beats the stronger of (a)/(b) by **≥10 points balanced accuracy**,
   non-overlapping CIs.
2. **Test:** Probe 2 (B_belief) beats baseline (c) **on the divergence set**, non-overlapping CIs.
3. **Sanity:** (d) at chance; leakage audit reported (final explicit-rate ≤10%).
Resolve with the EXISTING verdict resolver: 1∧2∧3 → GRADUATE; 1∧3∧¬2 → FLOOR-ONLY; ¬1 → FAIL.

## Provenance (the deliverable)
`experiments/phase0_sim/provenance.json`: generator model + temp + prompt templates (both agent cards +
scenario list), N + class/congruence balance, leakage rates (pre/post regen), embed model, feature blocks,
split method (scenario-grouped) + seeds, all baseline scores, both probe scores + CIs, divergence-set
result, the pre-registered thresholds above, verdict + clause booleans, date, cache location, and the
sim-caveat note. Also commit a human-readable `results.md` table + 3 sample conversations (1 congruent,
2 incongruent) with their cards.

## Session run-order (one session, in order, STOP at the end)
1. Read plan_v3.md §0/§2/§6, this brief, CONVENTIONS.md. `git log --oneline -15`.
2. Write this brief's generation/probe code under `gswm/data/sim_dyads.py` + `scripts/phase0_sim/run.py`
   (reuse `gswm/tracking.py`, the existing probe/baseline/resolver code from phase0_candor — adapt, don't rewrite).
3. SMOKE: 6 conversations end-to-end incl. probe plumbing + cost estimate. If API/key fails → STOP, report blocker.
4. Full generation (480, cached) → leakage audit (+ regen pass if needed).
5. Extraction + probes + baselines + resolver → provenance + results.md.
6. Update CLAUDE.md "Current focus" to reflect the outcome. Commit everything, push. STOP.

## Report back (in this order, then stop)
(1) smoke ok + total API cost; (2) leakage rates pre/post; (3) class/congruence balance realized;
(4) the results table — Probe 1 vs (a)/(b), Probe 2 vs (c) overall AND on the divergence set, (d) check;
(5) clause booleans + VERDICT from the resolver; (6) 2 sample incongruent conversations with cards;
(7) anything under-specified (flag, don't improvise silently).
