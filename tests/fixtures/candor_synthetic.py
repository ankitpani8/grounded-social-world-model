"""Synthetic CANDOR corpus fixture for T0/T1 instrument smoke-testing.

Creates a convokit.Corpus with EXACTLY the CANDOR ConvoKit schema but random
Likert values (1–7) and dummy utterances.  Designed so the speaker-grouped
split logic is exercised: three speaker clusters plus three singleton
conversations ensure the Union-Find grouper sees both multi-conversation
speakers and clean singletons.

Fixture scores are MEANINGLESS BY DESIGN.  The fixture exists to verify that
the pipeline runs end-to-end with correct shapes and no speaker leakage.
NEVER interpret or record fixture numbers as results.

Speaker / conversation layout
------------------------------
Cluster A  (convos CONV_0, CONV_1, CONV_2 — speakers SP_00..SP_03):
  CONV_0: SP_00 × SP_01
  CONV_1: SP_00 × SP_02   ← SP_00 recurs
  CONV_2: SP_01 × SP_03   ← SP_01 recurs

Cluster B  (convos CONV_3, CONV_4 — speakers SP_04..SP_06):
  CONV_3: SP_04 × SP_05
  CONV_4: SP_04 × SP_06   ← SP_04 recurs

Singletons (one conversation each):
  CONV_5: SP_07 × SP_08
  CONV_6: SP_09 × SP_10
  CONV_7: SP_11 × SP_12
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

# ── Layout constants ──────────────────────────────────────────────────────────

N_CONVERSATIONS = 8
LIKERT_MIN = 1
LIKERT_MAX = 7

_PAIRS: list[tuple[str, str, str]] = [
    ("CONV_0", "SP_00", "SP_01"),
    ("CONV_1", "SP_00", "SP_02"),
    ("CONV_2", "SP_01", "SP_03"),
    ("CONV_3", "SP_04", "SP_05"),
    ("CONV_4", "SP_04", "SP_06"),
    ("CONV_5", "SP_07", "SP_08"),
    ("CONV_6", "SP_09", "SP_10"),
    ("CONV_7", "SP_11", "SP_12"),
]

_ALL_SPEAKER_IDS = sorted({sp for _, a, b in _PAIRS for sp in (a, b)})

_DEMO_POOL: dict[str, list] = {
    "sex":      ["M", "F", "NB"],
    "politics": ["liberal", "conservative", "moderate"],
    "race":     ["white", "hispanic", "black", "asian"],
    "edu":      ["hs", "some_college", "bachelors", "graduate"],
    "employ":   ["full_time", "part_time", "unemployed", "student"],
    "age":      list(range(20, 65)),
}

_UTTERANCE_POOL = [
    "That's really interesting, I hadn't thought of it that way.",
    "Yeah, I feel pretty much the same about it.",
    "What do you like to do in your spare time?",
    "I've been learning a lot of new things recently.",
    "Honestly, I'm not entirely sure how I feel about that.",
    "That's funny, I can totally relate to that.",
    "Do you have any strong opinions on this topic?",
    "I find that really fascinating, tell me more.",
    "It was really nice talking to you today.",
    "I think we have a lot in common actually.",
    "That's a really good point I hadn't considered.",
    "I guess we see things differently on that one.",
]

_SURVEY_FIELDS = [
    "i_like_you", "you_like_me",
    "i_am_funny", "you_are_funny",
    "i_am_polite", "you_are_polite",
]


def make_synthetic_corpus(seed: int = 42):
    """Return (corpus, speakers_df).

    corpus      — convokit.Corpus with full CANDOR schema
    speakers_df — pd.DataFrame matching 0speakers.csv long format
                  (columns: speaker_id, convo_id)
    """
    from convokit import Corpus, Utterance, Speaker  # type: ignore[import]

    rng = random.Random(seed)

    # ── Speakers ──────────────────────────────────────────────────────────────
    speakers: dict[str, Speaker] = {
        sp_id: Speaker(
            id=sp_id,
            meta={
                field: rng.choice(pool)
                for field, pool in _DEMO_POOL.items()
            },
        )
        for sp_id in _ALL_SPEAKER_IDS
    }

    # ── Utterances + per-conversation survey metadata ──────────────────────
    all_utterances: list[Utterance] = []
    conv_meta: dict[str, dict] = {}

    for conv_id, sp_A, sp_B in _PAIRS:
        # 4 utterances per conversation (A B A B, in order)
        schedule = [sp_A, sp_B, sp_A, sp_B]
        prev: str | None = None
        for i, sp_id in enumerate(schedule):
            utt_id = f"{conv_id}_u{i}"
            utt = Utterance(
                id=utt_id,
                speaker=speakers[sp_id],
                conversation_id=conv_id,
                reply_to=prev,
                timestamp=float(i * 3),
                text=rng.choice(_UTTERANCE_POOL),
                meta={"start": float(i * 3), "stop": float(i * 3 + 2)},
            )
            all_utterances.append(utt)
            prev = utt_id

        def _lik() -> int:
            return rng.randint(LIKERT_MIN, LIKERT_MAX)

        conv_meta[conv_id] = {
            "speaker_A": sp_A,
            **{
                field: {sp_A: _lik(), sp_B: _lik()}
                for field in _SURVEY_FIELDS
            },
        }

    corpus = Corpus(utterances=all_utterances)

    # Inject conversation metadata after corpus construction
    for conv in corpus.iter_conversations():
        if conv.id in conv_meta:
            conv.meta.update(conv_meta[conv.id])

    # ── 0speakers.csv equivalent ──────────────────────────────────────────────
    rows = [
        {"speaker_id": sp, "convo_id": conv_id}
        for conv_id, sp_A, sp_B in _PAIRS
        for sp in (sp_A, sp_B)
    ]
    speakers_df = pd.DataFrame(rows)

    return corpus, speakers_df


def save_fixture(target_dir: Path, seed: int = 42) -> None:
    """Persist corpus + 0speakers.csv under target_dir for path-based loading."""
    target_dir.mkdir(parents=True, exist_ok=True)
    corpus, speakers_df = make_synthetic_corpus(seed)
    corpus.dump("corpus", base_path=str(target_dir))
    speakers_df.to_csv(target_dir / "0speakers.csv", index=False)
    print(f"[fixture] saved to {target_dir}")


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tests/fixtures/candor_corpus")
    save_fixture(out)
