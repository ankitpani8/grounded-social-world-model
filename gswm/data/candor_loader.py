"""CANDOR (ConvoKit) corpus → assembly DataFrame.

ConvoKit CANDOR schema (convokit.cornell.edu/documentation/candor.html):
  convo.meta['speaker_A']        str  — id of speaker arbitrarily labelled A
  convo.meta[field][speaker_id]  numeric — per-speaker Likert response
  speaker.meta['sex' / 'politics' / 'race' / 'edu' / 'employ' / 'age']

Assembly table: ONE ROW per conversation (dyad).
Derived divergence columns:
  divergence_A = |B.i_like_you − A.you_like_me|   (A's mind-reading error)
  divergence_B = |A.i_like_you − B.you_like_me|   (B's mind-reading error)
  max_divergence = max(divergence_A, divergence_B)
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

SURVEY_FIELDS = [
    "i_like_you",    "you_like_me",
    "i_am_funny",    "you_are_funny",
    "i_am_polite",   "you_are_polite",
]
FIRST_ORDER_FIELDS  = ["i_like_you",  "i_am_funny",  "i_am_polite"]
SECOND_ORDER_FIELDS = ["you_like_me", "you_are_funny", "you_are_polite"]
DEMO_FIELDS = ["sex", "politics", "race", "edu", "employ", "age"]

_ASSEMBLY_COLUMNS: list[str] = (
    ["convo_id", "speaker_A_id", "speaker_B_id"]
    + [f"A_{f}" for f in SURVEY_FIELDS]
    + [f"B_{f}" for f in SURVEY_FIELDS]
    + [f"A_{d}" for d in DEMO_FIELDS]
    + [f"B_{d}" for d in DEMO_FIELDS]
    + ["A_transcript", "B_transcript", "transcript",
       "divergence_A", "divergence_B", "max_divergence"]
)


def assembly_columns() -> list[str]:
    return list(_ASSEMBLY_COLUMNS)


def _get_utterances(corpus, conv):
    """Compatibility shim for different ConvoKit versions."""
    try:
        return list(conv.iter_utterances())
    except AttributeError:
        return [corpus.get_utterance(uid) for uid in conv.get_utterance_ids()]


def _iter_conversations(corpus):
    """Compatibility shim for different ConvoKit versions."""
    try:
        return corpus.iter_conversations()
    except AttributeError:
        return corpus.get_conversations().values()


def load_corpus(corpus_or_path: Union[str, Path, object]) -> pd.DataFrame:
    """ConvoKit CANDOR corpus → assembly DataFrame.

    Accepts a convokit.Corpus object or a path to a saved corpus directory.
    Skips conversations with fewer than 2 speakers or missing speaker_A meta.
    Returns empty DataFrame (correct columns) if corpus is empty.
    """
    try:
        from convokit import Corpus  # type: ignore[import]
    except ImportError as exc:
        raise ImportError("pip install convokit") from exc

    corpus = (
        Corpus(filename=str(corpus_or_path))
        if not hasattr(corpus_or_path, "iter_conversations")
        else corpus_or_path
    )

    rows: list[dict] = []
    for conv in _iter_conversations(corpus):
        utts = _get_utterances(corpus, conv)
        sp_ids = sorted({u.speaker.id for u in utts})
        if len(sp_ids) < 2:
            continue

        sp_A = conv.meta.get("speaker_A") or sp_ids[0]
        sp_B = next((s for s in sp_ids if s != sp_A), None)
        if sp_B is None:
            continue

        row: dict = {"convo_id": conv.id, "speaker_A_id": sp_A, "speaker_B_id": sp_B}

        for field in SURVEY_FIELDS:
            d = conv.meta.get(field) or {}
            row[f"A_{field}"] = d.get(sp_A)
            row[f"B_{field}"] = d.get(sp_B)

        for label, sp_id in (("A", sp_A), ("B", sp_B)):
            try:
                sp_meta = corpus.get_speaker(sp_id).meta or {}
            except Exception:
                sp_meta = {}
            for demo in DEMO_FIELDS:
                row[f"{label}_{demo}"] = sp_meta.get(demo)

        A_utts: list[str] = []
        B_utts: list[str] = []
        all_utts: list[str] = []
        for utt in utts:
            txt = (utt.text or "").strip()
            if not txt:
                continue
            all_utts.append(txt)
            (A_utts if utt.speaker.id == sp_A else B_utts).append(txt)

        row["A_transcript"] = " ".join(A_utts)
        row["B_transcript"] = " ".join(B_utts)
        row["transcript"]   = " ".join(all_utts)

        def _d(x, y):
            return abs(float(x) - float(y)) if (x is not None and y is not None) else None

        row["divergence_A"]   = _d(row.get("B_i_like_you"), row.get("A_you_like_me"))
        row["divergence_B"]   = _d(row.get("A_i_like_you"), row.get("B_you_like_me"))
        divs = [v for v in (row["divergence_A"], row["divergence_B"]) if v is not None]
        row["max_divergence"] = max(divs) if divs else None

        rows.append(row)

    return (
        pd.DataFrame(rows, columns=_ASSEMBLY_COLUMNS)
        if rows
        else pd.DataFrame(columns=_ASSEMBLY_COLUMNS)
    )


def load_speakers_csv(path: Union[str, Path]) -> pd.DataFrame:
    """0speakers.csv → long-form DataFrame with columns [speaker_id, convo_id].

    Handles two on-disk formats:
      Long:  columns include 'speaker_id' and ('convo_id' or 'conversation_id')
      Wide:  first column = speaker_id; remaining columns = convo_ids (one per cell,
             trailing NaN cells for speakers with fewer conversations than the max)
    """
    raw = pd.read_csv(path, dtype=str)
    cols = list(raw.columns)

    if len(cols) >= 2 and cols[1] in ("convo_id", "conversation_id"):
        return (
            raw.rename(columns={cols[0]: "speaker_id", cols[1]: "convo_id"})
               [["speaker_id", "convo_id"]]
               .dropna()
        )

    # Wide format
    sp_col = cols[0]
    result: list[dict] = []
    for _, row_data in raw.iterrows():
        sp = str(row_data[sp_col])
        for c in cols[1:]:
            v = row_data[c]
            if pd.notna(v) and str(v).strip():
                result.append({"speaker_id": sp, "convo_id": str(v).strip()})
    return pd.DataFrame(result, columns=["speaker_id", "convo_id"])


def build_speaker_groups(assembly_df: pd.DataFrame) -> dict[str, int]:
    """Return {convo_id: group_int} via Union-Find over (sp_A, sp_B) edges.

    All conversations sharing a speaker land in the same group.  Grouping
    on these IDs in GroupShuffleSplit / GroupKFold ensures no speaker
    appears in both train and test (speaker-grouped split).
    """
    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        root = x
        while parent.get(root, root) != root:
            root = parent[root]
        # path compression
        while parent.get(x, x) != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for _, r in assembly_df[["speaker_A_id", "speaker_B_id"]].iterrows():
        a, b = str(r["speaker_A_id"]), str(r["speaker_B_id"])
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        _union(a, b)

    roots = sorted({_find(s) for s in parent})
    root_to_int = {root: idx for idx, root in enumerate(roots)}

    return {
        str(r["convo_id"]): root_to_int[_find(str(r["speaker_A_id"]))]
        for r in assembly_df[["convo_id", "speaker_A_id"]].to_dict("records")
    }
