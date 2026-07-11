# Phase 0 (SIM) — Local-Embedder Probe (NON-GATED) · COLD-START BRIEF
*Work order for a FRESH Claude Code session with no prior conversation context. Everything needed is
in this file. Orient per CLAUDE.md first (read plan_v*.md, CONVENTIONS.md, `git log --oneline -20`, and
the latest `experiments/phase0_sim/**/provenance.json`), then execute this brief only. Render NO phase
verdict; do NOT alter the standing Phase 0 (SIM) FAIL in provenance. One session, then STOP.*

═══════════════════════════════════════════════════════════════════════════════
## 0. CONTEXT YOU NEED (this brief is downstream of 3 prior runs — do not re-litigate)
═══════════════════════════════════════════════════════════════════════════════
GSWM Phase 0 (SIM) is testing whether a FROZEN text substrate carries a readable social/attitude signal
— the project's own kill-test (plan §0/§5). The original probe FAILED; three diagnostics since then
established WHY and reframed the question. This brief is the 4th step. Prior results, all on the SAME
existing 457 simulated dyadic conversations (do NOT regenerate):

1. **The FAIL was a data artifact.** The generator encoded attitude in surface STYLE, not content.
   A_exclaim (exclamation-mark count) alone: η²=0.591; warm≈4.28 vs cold≈0.007 marks per conversation.
2. **D4 (the key prior number):** the original MiniLM probe scored raw balanced-acc 0.628, but when the
   11 surface-style features were linearly residualized OUT of the embeddings, it fell to **0.304 —
   BELOW 3-way chance.** MiniLM's entire apparent signal WAS the style. It carried no content signal.
3. **Ceiling run (Gemini-2.5-Flash CoT):** on the SUBTLE quartile Q1, balanced-acc **0.714** vs the Q1
   style baseline **0.579** (+0.135). Verdict was SIGNAL-RECOVERABLE: a strong reader reads attitude
   from content when surface tells are absent. Human-verified `cold_least_stylized` set: 8/10 (CoT).
4. **Known data limits (carry as caveats, do not try to fix here):** Q1 is cold-sparse (18/115 cold);
   warm↔neutral is muddy even for Gemini (systematic neutral→warm conflation). THEREFORE the gated axis
   here is **cold-vs-not-cold**; 3-way and warm-vs-neutral are reported but NOT gated.

**This brief's question (NON-GATED):** does a stronger FROZEN local embedder read subtle attitude that
MiniLM couldn't — specifically, does it clear the style FLOOR and (cleanest of all) residualize ABOVE
chance where MiniLM went to 0.304? We do NOT require reaching the Gemini ceiling; a frozen embedder is
not a reasoner. Landing between floor and ceiling is a POSITIVE result.

Two prior runs were killed/closed and are NOT to be repeated: (a) a Qwen2.5-32B hidden-state probe —
it silently fell back to nf4 4-bit quantization to fit VRAM, which corrupts the activations being
probed; **NEVER quantize the substrate in this project.** (b) The long prior session is being retired;
this is a fresh session by design.

═══════════════════════════════════════════════════════════════════════════════
## 1. INPUTS TO LOCATE (fail loudly if missing — do NOT silently recompute)
═══════════════════════════════════════════════════════════════════════════════
- **Conversations:** `experiments/phase0_sim/conversations.json` — 457 records, each with `conv_id`,
  `scenario_id`, `A_state` ∈ {cold,neutral,warm}, `B_belief`, `congruent`, speaker-tagged `turns`.
- **Style features (11-dim) per conversation** from the autopsy (A_exclaim, A_avg_len, A_words,
  A_punct_rate, A_pos_ratio, A_sentiment, A_ttr, A_period, A_ellipsis, A_question, A_neg_ratio). If
  persisted, reuse; else recompute with the SAME definitions used in the autopsy (check
  `experiments/phase0_sim/diagnostic/`).
- **Leakiness score + quartile assignment per conversation** from the ceiling run
  (`experiments/phase0_sim/ceiling/`): leakiness = style-LR OOF confidence margin (max-prob − 2nd-max).
  Quartiles Q1(subtle)…Q4(theatrical), cut points from that run. **You MUST reuse these exact quartile
  assignments** so results stay comparable to the 0.71 ceiling. If the file is missing → STOP and report;
  do not invent a new quartiling.

═══════════════════════════════════════════════════════════════════════════════
## 2. PRE-REGISTERED BANDS (LOCKED before any score exists — IMMUTABLE)
═══════════════════════════════════════════════════════════════════════════════
Evaluation axis: **cold-vs-not-cold**, quartile **Q1 (subtle)**, scenario-grouped splits, ≥5 seeds,
balanced accuracy + 95% CI.

- **FLOOR = 0.58** (Q1 style baseline — surface form only).
- **CEILING = 0.71** (Gemini CoT Q1 — strong-reader content extraction).
- **PRIMARY read (cleanest, stands alone, no ceiling needed): style-residualized balanced-acc vs chance
  (0.50 binary).** Residualize the 11 style features OUT of the embeddings, re-probe cold-vs-not-cold.
  Above 0.50 with non-overlapping CI ⟹ the substrate carries content signal MiniLM did not (MiniLM = 0.304).

**Decision rule (locked — report which obtains; this is NOT a phase verdict):**
1. **At/below FLOOR** (raw Q1 bal-acc ≤ 0.58, CI overlaps floor) → substrate read only style → text-
   substrate limit → modality moves up.
2. **Above FLOOR, non-overlapping CI vs floor** → premise SUPPORTED → later proceed to a properly
   regenerated dataset for real Phase 1 work.
3. **Between / muddy CIs** → "carries some signal, imperfect" → recorded WITH caveats, not a pass.

Numerically-above is never sufficient; the CI-separation test governs. Do NOT recompute or relax these.

═══════════════════════════════════════════════════════════════════════════════
## 3. SUBSTRATE (frozen, FULL PRECISION, must fit clean — NEVER quantize)
═══════════════════════════════════════════════════════════════════════════════
A frozen ~7–8B embedding model at **FP16/BF16** that FITS on the available Kaggle GPU (2×T4 ≈ 32GB, or
P100 16GB) with extraction headroom. Candidate primary: a current strong ~7–8B embedder
(e.g. `Qwen3-Embedding-8B` or `intfloat/e5-mistral-7b-instruct`). **Before the full run, verify it loads
FP16 within VRAM with headroom; if it does NOT fit clean, DROP to a smaller full-precision embedder
(e.g. `BAAI/bge-large-en-v1.5`, `thenlper/gte-large`, `intfloat/e5-large-v2`) and LOG the choice.
Under no circumstances fall back to int4/nf4 quantization** — that is why the 32B run was killed.
Frozen, `eval()`, `no_grad()`, never trained.

Pooling: use the model card's designated pooling (CLS / mean / last-token) as primary; a purpose-built
embedder's designated sentence output is the right object (unlike a generative LLM). If it exposes
hidden layers cheaply, additionally sweep 2–3; otherwise the single embedding is fine. Document it.

Extract over **A's turns only** (first-order A_state cell), one vector per conversation.

═══════════════════════════════════════════════════════════════════════════════
## 4. TASKS (smoke-test on 3 convs / CPU or single GPU before the full run)
═══════════════════════════════════════════════════════════════════════════════
**E0 · Load + smoke.** Confirm FP16 load within VRAM (report VRAM used/avail + **quant=none**). Extract
on 3 convs; assert shapes, no NaNs, A-turn-only masking correct. Report which model + pooling actually used.

**E1 · Extract (only expensive step).** All 457 → one embedding per conv. Save features and carry
`A_state`, `B_belief`, `congruent`, `scenario_id`, the 11 style features, and the reused leakiness
quartile. Store under `experiments/phase0_sim/embedder/feats/` (+ HF mirror `ankitpani/gswm-sim-embedder-feats`
per conventions). Backbone never runs again after this.

**E2 · Probe + the locked reads (CPU, sklearn).** Scenario-grouped split, ≥5 seeds, bal-acc + macro-F1
+ 95% CI throughout.
- **(PRIMARY) Residualized read** — project the 11 style features out of the embeddings, probe
  cold-vs-not-cold on residuals, Q1 + overall, vs chance 0.50 with CI. THE MiniLM-beat test (MiniLM=0.304).
- **(band read) Raw read** — probe cold-vs-not-cold, Q1, vs FLOOR 0.58 / CEILING 0.71, CI-vs-floor.
- **(completeness, NOT gated) 3-way + warm-vs-neutral**, Q1 + overall (data muddy here — report only).
- **(controls) style baseline** (reproduce ~0.58 Q1) + **shuffled labels** (must be chance).
- **(leakiness slope) cold-vs-not-cold bal-acc per quartile Q1→Q4** + slope direction. Flat = reads
  content; high-at-Q4-collapsing-at-Q1 = still leaning on tells (flatters the raw number — flag it).

**E3 · Human-verified tie-out.** For these 10 `cold_least_stylized` conv_ids (all true=cold), report
cold-vs-not-cold correctness and compare hit-count to Gemini (direct 5/10, CoT 8/10):
`conv_0332, conv_0410, conv_0344, conv_0208, conv_0020, conv_0307, conv_0310, conv_0278, conv_0091, conv_0191`.

═══════════════════════════════════════════════════════════════════════════════
## 5. REPORT BACK (numbered — the architect checks clause-by-clause)
═══════════════════════════════════════════════════════════════════════════════
1. **E0/E1:** model, VRAM used/avail, **quant=none confirmed**, pooling/layers, N extracted, feature path.
2. **PRIMARY:** residualized cold-vs-not-cold bal-acc (Q1 + overall) vs chance, with CI. Does it beat
   chance where MiniLM fell to 0.304? State plainly.
3. **Band read:** raw Q1 cold-vs-not-cold bal-acc + CI, positioned in 0.58–0.71, CI-vs-floor result.
4. **Completeness:** 3-way + warm-vs-neutral (Q1 + overall); style baseline + shuffled controls.
5. **Leakiness slope:** per-quartile table + slope direction + the flatters/honest read.
6. **E3:** the 10 hits, vs Gemini's counts.
7. **Which of the 3 locked decision-rule outcomes obtains**, stated against the pre-registered bands
   (NOT a phase verdict, NOT a re-derived threshold). Plus surprises.

═══════════════════════════════════════════════════════════════════════════════
## 6. HARD CONSTRAINTS
═══════════════════════════════════════════════════════════════════════════════
- **NON-GATED.** No GRADUATE/FAIL phase verdict; the Phase 0 (SIM) FAIL stands in provenance. This
  informs the re-scope only.
- **Bands are pre-registered and immutable.** Do not recompute floor/ceiling, add thresholds, or read a
  below-floor result as a pass.
- **No quantization, ever.** Full-precision embedder, or a smaller full-precision one (logged) — never nf4/int4.
- **No regeneration.** Reuse the 457. A-turns only. Scenario-grouped splits. ≥5 seeds. Worst-case Q1 +
  slope, not just averages. Reuse the ceiling run's quartile assignments (fail loudly if missing).
- Commit outputs + `provenance.json` under `experiments/phase0_sim/embedder/` (model id + quant=none,
  pooling, ALL scores incl. residualized, the bands, slope, E3 hits, which locked outcome obtains).
- **One session.** Produce the 7-item report, then STOP. Do NOT begin regeneration or Phase 1.
```
