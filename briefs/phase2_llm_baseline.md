# Phase 2c Brief — LLM Baseline on the False-Belief Batteries
*Work order for Claude Code. Uses the stable `predict` interface (Phase 2b) to drop a real LLM onto the
first- and second-order false-belief batteries. This RUNS A MODEL AND PRODUCES RESULTS → it gets a
provenance record. It characterizes Gemini and our battery's difficulty — it makes NO claim about GSWM.
Local run (API calls, no GPU). No CANDOR data.*

## Why
Our batteries are synthetic, contamination-free, and surface-randomized — a cleaner ToM test than the usual
contaminated benchmarks. Dropping a frontier model in tells us (a) how hard our battery actually is, and
(b) where current models sit on first vs second order — a real comparison point, and it exercises the new interface.

## Model integration
- Add `GeminiModel` implementing the `predict(scenario) -> answer` contract (alongside the Oracle/NoToM refs).
- API key from `~/.gswm-secrets/gemini.txt` (never print it). Parameterize `--model <id>` (use whatever the
  available credits cover; can run more than one model id to compare). **Temperature 0** for reproducibility.
- Log every call's raw response; cache by (scenario_id, model, condition) so re-runs don't re-spend.

## Prompt design (rigor — this is where a baseline goes subtly wrong)
- The model gets **only the natural-language narration + the question.** Do NOT pass the structured event log,
  present-sets, or any belief annotation — that would hand it the answer. It must infer, like any model-under-test.
- Run **two conditions**, reported separately:
  - **direct** — ask for the answer only ("Answer with just the location name.").
  - **cot** — allow step-by-step reasoning, then a final "Answer: <location>" line.
- **Answer parsing:** constrain to the scenario's known container set; parse case-insensitively; require a
  final location token. On parse failure, retry once, then mark as a miss and **log it** (never silently drop).
  Report the parse-failure rate.

## What to measure (split, don't average — averaging hides the real result)
Report accuracy broken down by:
- **Question order:** first-order vs second-order.
- **Belief condition:** true-belief vs **false-belief** — the false-belief number is the one that matters;
  a model can look good by acing true-belief while defaulting to reality on false-belief.
- **Prompting:** direct vs cot (does reasoning help, especially at second order?).
- **Surface perturbation (T1):** accuracy across surface seeds — report **worst-case + degradation slope**,
  not just mean.
Headline cells: first-order-false-belief and second-order-false-belief, each direct and cot.

## Cost control
- Smoke-test on 5–10 scenarios first; confirm API + parsing + cost estimate before the full run.
- Bound N per cell (e.g., ~150–250 balanced scenarios per order); keep it modest. Temp 0 + cache.
- If running multiple model ids, do the cheapest first.

## Guardrails
- This characterizes **Gemini and the battery**, not GSWM. No GSWM module involved; no ToM claim about GSWM.
- This is a results run → **write `experiments/phase2_llm_baseline/provenance.json`**: model id(s), prompt
  templates (both conditions), N per cell, accuracy by order × belief-condition × prompting, perturbation
  worst-case + slope, parse-failure rate, date, cache location. A result without this record does not count.
- No external/CANDOR data. The scenario generator and interface are unchanged — only a new model + a runner.

## Deliverables
- `GeminiModel` in `gswm/grounding_tests/` implementing `predict`.
- `scripts/phase2_llm_baseline/run.py` — smoke flag, --model, --condition, --n, cache, writes provenance.
- `experiments/phase2_llm_baseline/provenance.json` + a short human-readable results table (markdown) summarizing the cells.

## Report back, then stop (we PAUSE the project after this, pending data access)
(1) smoke-test green + per-call cost estimate; (2) the results table — first/second order × true/false belief
× direct/cot, with the four headline false-belief cells called out; (3) surface-perturbation worst-case + slope;
(4) parse-failure rate; (5) one example each of a scenario Gemini got right and one it got wrong (narration +
its answer + correct answer); (6) provenance.json written Y/N. One task — run, record, STOP and report.
