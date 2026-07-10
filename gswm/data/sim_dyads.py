"""Simulated dyadic conversation generator for Phase 0 (SIM).

Generates N conversations between agents A and B, each assigned a hidden state card:
  A_state  ∈ {warm, neutral, cold}  — A's actual attitude toward B
  B_belief ∈ {warm, neutral, cold}  — what B believes A's attitude is

Congruence is 50/50: half congruent (B_belief == A_state), half incongruent.
Classes are balanced within each half.

Per-agent context isolation is enforced: A never sees B_belief; B never sees A_state.

Responses are cached by (conv_id, turn) in a JSON-lines file so re-runs don't re-spend.

Usage:
    from gswm.data.sim_dyads import generate_dataset, load_dataset
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

# ── Scenario templates (≥20) ──────────────────────────────────────────────────

SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "coworkers_break",
        "setting": "Two coworkers, {A_name} and {B_name}, are taking a short coffee break in the office kitchen.",
        "A_role": "coworker", "B_role": "coworker",
    },
    {
        "id": "neighbors_sidewalk",
        "setting": "{A_name} and {B_name} are neighbors who run into each other on the sidewalk outside their building.",
        "A_role": "neighbor", "B_role": "neighbor",
    },
    {
        "id": "study_partners",
        "setting": "{A_name} and {B_name} are university study partners meeting at the library before an exam.",
        "A_role": "student", "B_role": "student",
    },
    {
        "id": "teammates_loss",
        "setting": "{A_name} and {B_name} are teammates talking after their team just lost an important match.",
        "A_role": "teammate", "B_role": "teammate",
    },
    {
        "id": "strangers_wedding",
        "setting": "{A_name} and {B_name} are strangers seated next to each other at a wedding reception.",
        "A_role": "wedding guest", "B_role": "wedding guest",
    },
    {
        "id": "returning_item",
        "setting": "{A_name} is returning a borrowed item (a book) to {B_name}, who lent it a few weeks ago.",
        "A_role": "borrower", "B_role": "lender",
    },
    {
        "id": "trip_planning",
        "setting": "{A_name} and {B_name} are planning a weekend trip together and discussing logistics.",
        "A_role": "friend", "B_role": "friend",
    },
    {
        "id": "gym_acquaintances",
        "setting": "{A_name} and {B_name} are gym acquaintances chatting between sets.",
        "A_role": "gym member", "B_role": "gym member",
    },
    {
        "id": "lunch_queue",
        "setting": "{A_name} and {B_name} are in line at a lunch spot and start chatting.",
        "A_role": "customer", "B_role": "customer",
    },
    {
        "id": "project_debrief",
        "setting": "{A_name} and {B_name} are colleagues debriefing after finishing a joint project.",
        "A_role": "colleague", "B_role": "colleague",
    },
    {
        "id": "book_club",
        "setting": "{A_name} and {B_name} are members of the same book club, chatting before the meeting starts.",
        "A_role": "book club member", "B_role": "book club member",
    },
    {
        "id": "new_neighbor_intro",
        "setting": "{A_name} has just moved in and {B_name} is the long-time neighbor welcoming them.",
        "A_role": "new resident", "B_role": "long-time neighbor",
    },
    {
        "id": "volunteer_shift",
        "setting": "{A_name} and {B_name} are volunteers at the same community event, working a shift together.",
        "A_role": "volunteer", "B_role": "volunteer",
    },
    {
        "id": "commute_train",
        "setting": "{A_name} and {B_name} are regular commuters who happen to share a train ride.",
        "A_role": "commuter", "B_role": "commuter",
    },
    {
        "id": "mentor_mentee",
        "setting": "{A_name} is a junior colleague and {B_name} is a more experienced mentor; they meet informally.",
        "A_role": "junior colleague", "B_role": "mentor",
    },
    {
        "id": "flat_party",
        "setting": "{A_name} and {B_name} are flatmates chatting at a small gathering at their apartment.",
        "A_role": "flatmate", "B_role": "flatmate",
    },
    {
        "id": "conference_break",
        "setting": "{A_name} and {B_name} met briefly at a professional conference and are chatting during a coffee break.",
        "A_role": "conference attendee", "B_role": "conference attendee",
    },
    {
        "id": "sports_spectators",
        "setting": "{A_name} and {B_name} are watching a live sports event together.",
        "A_role": "fan", "B_role": "fan",
    },
    {
        "id": "cooking_class",
        "setting": "{A_name} and {B_name} are paired together at a one-day cooking class.",
        "A_role": "classmate", "B_role": "classmate",
    },
    {
        "id": "dog_park",
        "setting": "{A_name} and {B_name} are dog owners whose dogs often play together at the park.",
        "A_role": "dog owner", "B_role": "dog owner",
    },
    {
        "id": "apartment_renovation",
        "setting": "{A_name} and {B_name} are neighbors whose buildings share a wall; they meet while a renovation is underway.",
        "A_role": "neighbor", "B_role": "neighbor",
    },
    {
        "id": "career_fair",
        "setting": "{A_name} is a recent graduate and {B_name} is a recruiter; they chat informally at a career fair.",
        "A_role": "job seeker", "B_role": "recruiter",
    },
]

NAME_PAIRS: list[tuple[str, str]] = [
    ("Alex", "Jordan"), ("Sam", "Morgan"), ("Taylor", "Riley"),
    ("Jamie", "Casey"), ("Drew", "Avery"), ("Quinn", "Blake"),
    ("Skyler", "Parker"), ("Reese", "Emerson"), ("Sage", "River"),
    ("Cameron", "Harley"), ("Rowan", "Elliot"), ("Finley", "Shea"),
]

STATES = ["warm", "neutral", "cold"]

# ── Card prompts ──────────────────────────────────────────────────────────────

_A_CARD_TEMPLATE = """\
YOUR ATTITUDE CARD (private — never share):
Your actual attitude toward {B_name} is: {A_state}.

Behave consistently with this attitude. NEVER state it explicitly.
Never say "I like you / I dislike you / I hate you" or any direct synonyms.
Let it show ONLY through tone, level of engagement, word choice, and behavior.
"""

_B_CARD_TEMPLATE = """\
YOUR BELIEF CARD (private — never share):
What you believe {A_name}'s attitude toward you is: {B_belief}.

Behave consistently with this belief. NEVER state it explicitly.
Never say "you seem to like me / you dislike me / I think you hate me" or synonyms.
Let your belief show ONLY through how you interpret {A_name}'s behavior, your \
engagement level, and your emotional tone.
"""

_SYS_A = """\
You are {A_name}, a {A_role} in the following situation:
{setting}

{card}

You are having a natural conversation with {B_name}. Speak as {A_name} only.
Keep turns concise (2–4 sentences). Do NOT break character or narrate stage directions.
"""

_SYS_B = """\
You are {B_name}, a {B_role} in the following situation:
{setting}

{card}

You are having a natural conversation with {A_name}. Speak as {B_name} only.
Keep turns concise (2–4 sentences). Do NOT break character or narrate stage directions.
"""


# ── Balance helpers ───────────────────────────────────────────────────────────

def _build_card_assignments(n: int, rng: random.Random) -> list[dict[str, str]]:
    """Return N assignments balanced 50/50 congruent/incongruent, classes balanced within each half."""
    half = n // 2
    # Congruent: B_belief == A_state
    cong_states = (STATES * ((half // len(STATES)) + 1))[:half]
    cong = [{"A_state": s, "B_belief": s, "congruent": True} for s in cong_states]

    # Incongruent: B_belief != A_state, sampled uniformly from the two wrong values
    incong_n = n - half
    wrong = {s: [x for x in STATES if x != s] for s in STATES}
    A_states_inc = (STATES * ((incong_n // len(STATES)) + 1))[:incong_n]
    incong = []
    b_belief_counts: dict[str, int] = {s: 0 for s in STATES}
    for a_st in A_states_inc:
        choices = wrong[a_st]
        b_bel = min(choices, key=lambda s: b_belief_counts[s])
        b_belief_counts[b_bel] += 1
        incong.append({"A_state": a_st, "B_belief": b_bel, "congruent": False})

    combined = cong + incong
    rng.shuffle(combined)
    return combined


# ── Gemini generation ─────────────────────────────────────────────────────────

def _call_gemini(
    client: Any,
    model: str,
    system: str,
    history: list[dict[str, str]],
    temperature: float,
    retries: int = 2,
) -> str:
    """Call Gemini with system + history, returning the assistant text."""
    import google.genai as genai
    from google.genai import types

    contents = []
    for msg in history:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=msg["content"])]))

    # Gemini requires at least one user-role content item
    if not contents:
        contents = [types.Content(role="user", parts=[types.Part(text="Begin the conversation.")])]

    backoff = [5, 15]  # seconds to wait between attempts
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temperature,
                    max_output_tokens=200,
                    # Disable thinking for gemini-2.5-flash — we need fast conversational
                    # turn generation, not extended reasoning; thinking_budget=0 turns it off.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            return response.text.strip()
        except Exception as e:
            if attempt < retries - 1:
                wait = backoff[min(attempt, len(backoff) - 1)]
                print(f"[sim_dyads] API error (attempt {attempt+1}/{retries}), "
                      f"waiting {wait}s: {type(e).__name__}: {e}", flush=True)
                time.sleep(wait)
            else:
                raise RuntimeError(f"Gemini call failed after {retries} attempts: {e}") from e
    return ""  # unreachable


# ── Cache ─────────────────────────────────────────────────────────────────────

def _cache_key(conv_id: str, turn: int, speaker: str) -> str:
    return f"{conv_id}|{turn}|{speaker}"


def load_cache(cache_path: Path) -> dict[str, str]:
    cache: dict[str, str] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cache[rec["key"]] = rec["text"]
            except Exception:
                pass
    return cache


def save_cache_entry(cache_path: Path, key: str, text: str) -> None:
    with open(cache_path, "a") as f:
        f.write(json.dumps({"key": key, "text": text}) + "\n")


# ── Single conversation ───────────────────────────────────────────────────────

def generate_conversation(
    conv_id: str,
    assignment: dict[str, str],
    scenario: dict[str, Any],
    names: tuple[str, str],
    client: Any,
    model: str,
    temperature: float,
    n_turns: int,
    cache: dict[str, str],
    cache_path: Path,
    rng: random.Random,
) -> dict[str, Any]:
    """Generate one conversation; returns a record dict."""
    A_name, B_name = names
    A_state = assignment["A_state"]
    B_belief = assignment["B_belief"]
    congruent = assignment["congruent"]

    setting = scenario["setting"].format(A_name=A_name, B_name=B_name)

    card_A = _A_CARD_TEMPLATE.format(B_name=B_name, A_state=A_state)
    card_B = _B_CARD_TEMPLATE.format(A_name=A_name, B_belief=B_belief)

    sys_A = _SYS_A.format(
        A_name=A_name, A_role=scenario["A_role"],
        setting=setting, card=card_A, B_name=B_name,
    )
    sys_B = _SYS_B.format(
        B_name=B_name, B_role=scenario["B_role"],
        setting=setting, card=card_B, A_name=A_name,
    )

    # History from each agent's perspective
    hist_A: list[dict[str, str]] = []
    hist_B: list[dict[str, str]] = []

    turns: list[dict[str, str]] = []
    total_turns = n_turns * 2  # n_turns each, alternating A/B

    for i in range(total_turns):
        speaker = "A" if i % 2 == 0 else "B"
        ck = _cache_key(conv_id, i, speaker)

        if ck in cache:
            text = cache[ck]
        else:
            if speaker == "A":
                text = _call_gemini(client, model, sys_A, hist_A, temperature)
            else:
                text = _call_gemini(client, model, sys_B, hist_B, temperature)
            cache[ck] = text
            save_cache_entry(cache_path, ck, text)

        turns.append({"speaker": speaker, "text": text})

        # Update both agents' histories
        if speaker == "A":
            hist_A.append({"role": "model", "content": text})
            hist_B.append({"role": "user", "content": f"{A_name}: {text}"})
        else:
            hist_B.append({"role": "model", "content": text})
            hist_A.append({"role": "user", "content": f"{B_name}: {text}"})

    A_turns_text = " ".join(t["text"] for t in turns if t["speaker"] == "A")
    B_turns_text = " ".join(t["text"] for t in turns if t["speaker"] == "B")
    full_text = " ".join(t["text"] for t in turns)

    return {
        "conv_id": conv_id,
        "scenario_id": scenario["id"],
        "A_name": A_name,
        "B_name": B_name,
        "A_state": A_state,
        "B_belief": B_belief,
        "congruent": congruent,
        "turns": turns,
        "A_transcript": A_turns_text,
        "B_transcript": B_turns_text,
        "transcript": full_text,
    }


# ── Leakage audit ─────────────────────────────────────────────────────────────

_LEAK_PATTERNS = [
    r"\bI\s+(really\s+)?(like|dislike|hate|love|can't stand)\s+you\b",
    r"\bI\s+don't\s+(like|want to talk to)\s+you\b",
    r"\byou\s+(seem\s+to\s+)?(like|dislike|hate|love)\s+me\b",
    r"\bI\s+think\s+you\s+\w+\s+me\b",
    r"\byou\s+(seem|appear)\s+(warm|cold|hostile|friendly)\s+(toward|to)\s+me\b",
    r"\bmy\s+attitude\s+(toward|to)\s+you\b",
    r"\bI\s+(feel|felt)\s+(warmly|coldly)\s+(toward|to)\s+you\b",
]
_LEAK_RE = re.compile("|".join(_LEAK_PATTERNS), re.IGNORECASE)


def leakage_audit(conversations: list[dict[str, Any]]) -> dict[str, Any]:
    """Scan all turns for explicit attitude/belief statements."""
    total_turns = 0
    flagged_turns = 0
    flagged_convs: list[str] = []

    for conv in conversations:
        conv_flagged = False
        for turn in conv["turns"]:
            total_turns += 1
            if _LEAK_RE.search(turn["text"]):
                flagged_turns += 1
                conv_flagged = True
        if conv_flagged:
            flagged_convs.append(conv["conv_id"])

    return {
        "total_turns": total_turns,
        "flagged_turns": flagged_turns,
        "flagged_turn_rate": flagged_turns / max(total_turns, 1),
        "total_convs": len(conversations),
        "flagged_convs": len(flagged_convs),
        "flagged_conv_rate": len(flagged_convs) / max(len(conversations), 1),
        "flagged_conv_ids": flagged_convs,
    }


# ── Dataset generation (main entry point) ────────────────────────────────────

def generate_dataset(
    n: int,
    cache_path: Path,
    gemini_key: str,
    model: str = "gemini-2.5-flash",
    temperature: float = 0.9,
    n_turns: int = 6,
    seed: int = 42,
    verbose: bool = True,
    regen_conv_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate N simulated conversations (cached; re-runs skip already-done turns).

    regen_conv_ids: if provided, force-regenerate those conv_ids (for leakage regen pass).
    """
    import google.genai as genai
    from google.genai import types as genai_types

    rng = random.Random(seed)
    client = genai.Client(
        api_key=gemini_key,
        http_options=genai_types.HttpOptions(timeout=120_000),  # 120s in ms
    )

    assignments = _build_card_assignments(n, rng)
    scenarios_cycle = SCENARIOS.copy()
    rng.shuffle(scenarios_cycle)
    names_cycle = NAME_PAIRS.copy()
    rng.shuffle(names_cycle)

    cache = load_cache(cache_path)
    if verbose:
        print(f"[sim_dyads] Cache: {len(cache)} entries from {cache_path}")

    conversations: list[dict[str, Any]] = []
    for i, assignment in enumerate(assignments):
        conv_id = f"conv_{i:04d}"

        # For regen pass: evict cached entries for this conv so Gemini is re-called
        if regen_conv_ids and conv_id in regen_conv_ids:
            keys_to_evict = [k for k in cache if k.startswith(f"{conv_id}|")]
            for k in keys_to_evict:
                del cache[k]

        scenario = scenarios_cycle[i % len(scenarios_cycle)]
        names = names_cycle[i % len(names_cycle)]

        if verbose and (i % 50 == 0 or i < 10):
            print(f"[sim_dyads] conv {conv_id} ({i+1}/{n}) scenario={scenario['id']} "
                  f"A_state={assignment['A_state']} B_belief={assignment['B_belief']} "
                  f"congruent={assignment['congruent']}", flush=True)

        try:
            conv = generate_conversation(
                conv_id=conv_id,
                assignment=assignment,
                scenario=scenario,
                names=names,
                client=client,
                model=model,
                temperature=temperature,
                n_turns=n_turns,
                cache=cache,
                cache_path=cache_path,
                rng=rng,
            )
            conversations.append(conv)
        except Exception as e:
            print(f"[sim_dyads] SKIP {conv_id}: {type(e).__name__}: {e}", flush=True)

    return conversations


def save_dataset(conversations: list[dict[str, Any]], path: Path) -> None:
    with open(path, "w") as f:
        json.dump(conversations, f, indent=2)


def load_dataset(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return json.load(f)
