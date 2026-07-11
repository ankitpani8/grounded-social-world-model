"""D0 Diplomacy corpus inspection — D0.1 through D0.5.

Source: DenisPeskoff/2020_acl_diplomacy (GitHub), master branch.
Reads train/validation/test JSONL from data/diplomacy/.
Writes provenance.json and README.md to experiments/diplomacy/d0_inspection/.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "diplomacy"
OUT_DIR = PROJECT_ROOT / "experiments" / "diplomacy" / "d0_inspection"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── helpers ───────────────────────────────────────────────────────────────────

FOLDS = ["train", "validation", "test"]
NOANNOTATION = "NOANNOTATION"


def load_fold(fold: str) -> list[dict]:
    path = DATA_DIR / f"{fold}.jsonl"
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def whitespace_tokens(text: str) -> int:
    return len(text.split())


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    idx = (len(sorted_vals) - 1) * p / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


# ── D0.1 — load + integrity check ─────────────────────────────────────────────

print("=== D0.1  Load + integrity check ===")

fold_data: dict[str, list[dict]] = {}
fold_stats: dict[str, dict] = {}

for fold in FOLDS:
    recs = load_fold(fold)
    fold_data[fold] = recs

    n_games: set[int] = set()
    n_msgs = 0
    n_speakers: set[str] = set()
    broken = 0

    for rec in recs:
        n_games.add(rec["game_id"])
        msgs = rec["messages"]
        # parallel array integrity: all arrays must match len(messages)
        arrays = ["sender_labels", "receiver_labels", "speakers", "receivers",
                  "relative_message_index", "absolute_message_index",
                  "seasons", "years"]
        for arr_name in arrays:
            if len(rec[arr_name]) != len(msgs):
                broken += 1
                print(f"  BROKEN: {fold} game {rec['game_id']} array {arr_name} "
                      f"len {len(rec[arr_name])} != msgs {len(msgs)}")
        n_msgs += len(msgs)
        n_speakers.update(rec["speakers"])
        n_speakers.update(rec["receivers"])

    fold_stats[fold] = {
        "n_games": len(n_games),
        "n_conversations": len(recs),   # each record = one dyadic conversation
        "n_messages": n_msgs,
        "n_speakers": len(n_speakers),
        "integrity_violations": broken,
    }
    print(f"  {fold}: games={len(n_games)}  convs={len(recs)}  msgs={n_msgs}  "
          f"speakers={len(n_speakers)}  violations={broken}")

totals = {
    "n_games": len({r["game_id"] for fold in FOLDS for r in fold_data[fold]}),
    "n_conversations": sum(s["n_conversations"] for s in fold_stats.values()),
    "n_messages": sum(s["n_messages"] for s in fold_stats.values()),
    "n_speakers": len({sp for fold in FOLDS for r in fold_data[fold]
                       for sp in r["speakers"] + r["receivers"]}),
}
print(f"  TOTAL: games={totals['n_games']}  convs={totals['n_conversations']}  "
      f"msgs={totals['n_messages']}  speakers={totals['n_speakers']}")


# ── D0.2 — label coverage + imbalance ─────────────────────────────────────────

print("\n=== D0.2  Label coverage + imbalance ===")


def label_stats(records: list[dict]) -> dict:
    sender_counts: Counter = Counter()
    receiver_counts: Counter = Counter()
    # 2x2 quadrant: sender (True/False) x receiver (True/False), drop NOANNOTATION
    quadrant: Counter = Counter()

    for rec in records:
        for sl, rl in zip(rec["sender_labels"], rec["receiver_labels"]):
            sender_counts[sl] += 1
            receiver_counts[rl] += 1
            if rl != NOANNOTATION:
                quadrant[(sl, rl)] += 1

    n_sender = sum(sender_counts.values())
    n_receiver = sum(receiver_counts.values())
    n_annotated = sum(quadrant.values())  # receiver != NOANNOTATION
    n_receiver_ann = n_annotated  # same thing

    sender_truth = sender_counts[True]
    sender_lie = sender_counts[False]
    receiver_truth = receiver_counts[True]
    receiver_lie = receiver_counts[False]
    receiver_none = receiver_counts[NOANNOTATION]

    # On annotated subset: Truth/Lie split
    ann_truth = receiver_counts[True]
    ann_lie = receiver_counts[False]

    # Quadrant naming: sender=Truth(True)/Lie(False) x receiver=Truth(True)/Lie(False)
    #   Straightforward: sender=T, receiver=T
    #   Cassandra:       sender=T, receiver=F (believed lie when truth)
    #   Caught:          sender=F, receiver=F (believed lie, correctly)
    #   Deceived:        sender=F, receiver=T (believed truth, incorrectly)
    quad_straight  = quadrant[(True,  True)]
    quad_cassandra = quadrant[(True,  False)]
    quad_caught    = quadrant[(False, False)]
    quad_deceived  = quadrant[(False, True)]
    n_quad = quad_straight + quad_cassandra + quad_caught + quad_deceived

    return {
        "n_messages": n_sender,
        "sender_truth_n": sender_truth,
        "sender_lie_n": sender_lie,
        "sender_truth_frac": sender_truth / n_sender if n_sender else 0,
        "sender_lie_frac": sender_lie / n_sender if n_sender else 0,
        "receiver_truth_n": receiver_truth,
        "receiver_lie_n": receiver_lie,
        "receiver_none_n": receiver_none,
        "receiver_truth_frac": receiver_truth / n_receiver if n_receiver else 0,
        "receiver_lie_frac": receiver_lie / n_receiver if n_receiver else 0,
        "receiver_none_frac": receiver_none / n_receiver if n_receiver else 0,
        # Annotated subset (receiver != NOANNOTATION)
        "annotated_n": n_annotated,
        "annotated_truth_n": ann_truth,
        "annotated_lie_n": ann_lie,
        "annotated_truth_frac": ann_truth / n_annotated if n_annotated else 0,
        "annotated_lie_frac": ann_lie / n_annotated if n_annotated else 0,
        # Quadrants
        "quad_n": n_quad,
        "quad_straightforward_n": quad_straight,
        "quad_cassandra_n": quad_cassandra,
        "quad_caught_n": quad_caught,
        "quad_deceived_n": quad_deceived,
        "quad_straightforward_frac": quad_straight / n_quad if n_quad else 0,
        "quad_cassandra_frac": quad_cassandra / n_quad if n_quad else 0,
        "quad_caught_frac": quad_caught / n_quad if n_quad else 0,
        "quad_deceived_frac": quad_deceived / n_quad if n_quad else 0,
    }


label_data: dict[str, dict] = {}
all_recs_flat = [r for fold in FOLDS for r in fold_data[fold]]

for fold in FOLDS:
    ls = label_stats(fold_data[fold])
    label_data[fold] = ls
    print(f"\n  {fold} ({ls['n_messages']} msgs):")
    print(f"    sender  — Truth {ls['sender_truth_n']} ({ls['sender_truth_frac']:.3f})  "
          f"Lie {ls['sender_lie_n']} ({ls['sender_lie_frac']:.3f})")
    print(f"    receiver — Truth {ls['receiver_truth_n']} ({ls['receiver_truth_frac']:.3f})  "
          f"Lie {ls['receiver_lie_n']} ({ls['receiver_lie_frac']:.3f})  "
          f"None {ls['receiver_none_n']} ({ls['receiver_none_frac']:.3f})")
    print(f"    annotated subset ({ls['annotated_n']} msgs): "
          f"Truth {ls['annotated_truth_n']} ({ls['annotated_truth_frac']:.3f})  "
          f"Lie {ls['annotated_lie_n']} ({ls['annotated_lie_frac']:.3f})")
    print(f"    quadrants (n={ls['quad_n']}): "
          f"Straightforward {ls['quad_straightforward_n']} ({ls['quad_straightforward_frac']:.3f})  "
          f"Cassandra {ls['quad_cassandra_n']} ({ls['quad_cassandra_frac']:.3f})  "
          f"Caught {ls['quad_caught_n']} ({ls['quad_caught_frac']:.3f})  "
          f"Deceived {ls['quad_deceived_n']} ({ls['quad_deceived_frac']:.3f})")

label_data["total"] = label_stats(all_recs_flat)
ls = label_data["total"]
print(f"\n  TOTAL ({ls['n_messages']} msgs):")
print(f"    [HEADLINE] Annotated receiver subset Truth/Lie: "
      f"Truth {ls['annotated_truth_n']} ({ls['annotated_truth_frac']:.3f})  "
      f"Lie {ls['annotated_lie_n']} ({ls['annotated_lie_frac']:.3f})")
print(f"    sender  — Truth {ls['sender_truth_n']} ({ls['sender_truth_frac']:.3f})  "
      f"Lie {ls['sender_lie_n']} ({ls['sender_lie_frac']:.3f})")
print(f"    receiver — None frac {ls['receiver_none_frac']:.3f}")
print(f"    quadrants: Straightforward {ls['quad_straightforward_n']} ({ls['quad_straightforward_frac']:.3f})  "
      f"Cassandra {ls['quad_cassandra_n']} ({ls['quad_cassandra_frac']:.3f})  "
      f"Caught {ls['quad_caught_n']} ({ls['quad_caught_frac']:.3f})  "
      f"Deceived {ls['quad_deceived_n']} ({ls['quad_deceived_frac']:.3f})")


# ── D0.3 — causal-context feasibility ─────────────────────────────────────────

print("\n=== D0.3  Causal-context feasibility ===")

# conversation lengths
conv_lengths = [len(r["messages"]) for fold in FOLDS for r in fold_data[fold]]
conv_lengths.sort()

# prefix lengths (in messages) across all target messages
# prefix at index k = k+1 messages (messages 0..k inclusive)
prefix_lengths: list[int] = []
for fold in FOLDS:
    for rec in fold_data[fold]:
        for k in range(len(rec["messages"])):
            prefix_lengths.append(k + 1)

# token proxy: concatenate messages 0..k for each target
prefix_token_counts: list[int] = []
for fold in FOLDS:
    for rec in fold_data[fold]:
        cum_tokens = 0
        for k, msg in enumerate(rec["messages"]):
            cum_tokens += whitespace_tokens(str(msg))
            prefix_token_counts.append(cum_tokens)

prefix_token_counts.sort()

n_over_512 = sum(1 for t in prefix_token_counts if t > 512)
n_over_4096 = sum(1 for t in prefix_token_counts if t > 4096)

conv_lengths_sorted = sorted(conv_lengths)
prefix_lengths_sorted = sorted(prefix_lengths)

conv_stats = {
    "min": conv_lengths_sorted[0],
    "median": percentile(conv_lengths_sorted, 50),
    "mean": sum(conv_lengths) / len(conv_lengths),
    "p90": percentile(conv_lengths_sorted, 90),
    "max": conv_lengths_sorted[-1],
}

prefix_stats = {
    "min": prefix_lengths_sorted[0],
    "median": percentile(prefix_lengths_sorted, 50),
    "mean": sum(prefix_lengths) / len(prefix_lengths),
    "p90": percentile(prefix_lengths_sorted, 90),
    "max": prefix_lengths_sorted[-1],
}

print(f"  Conversation lengths (msgs): min={conv_stats['min']}  "
      f"median={conv_stats['median']:.1f}  mean={conv_stats['mean']:.1f}  "
      f"p90={conv_stats['p90']:.1f}  max={conv_stats['max']}")
print(f"  Prefix lengths (msgs):       min={prefix_stats['min']}  "
      f"median={prefix_stats['median']:.1f}  mean={prefix_stats['mean']:.1f}  "
      f"p90={prefix_stats['p90']:.1f}  max={prefix_stats['max']}")
print(f"  Token proxy (whitespace): "
      f"prefixes >512 tokens: {n_over_512} / {len(prefix_token_counts)} "
      f"({n_over_512/len(prefix_token_counts):.3f})  "
      f"prefixes >4096 tokens: {n_over_4096} / {len(prefix_token_counts)} "
      f"({n_over_4096/len(prefix_token_counts):.3f})")
print("  (Token counts are whitespace-split proxies; actual BPE counts will differ.)")

# Verify relative_message_index is consecutive within each conversation
bad_ordering = 0
for fold in FOLDS:
    for rec in fold_data[fold]:
        rmi = rec["relative_message_index"]
        if rmi != list(range(len(rmi))):
            bad_ordering += 1
print(f"  Conversations with non-consecutive relative_message_index: {bad_ordering}")


# ── D0.4 — game-level grouping / fold straddling ──────────────────────────────

print("\n=== D0.4  Grouping unit / fold straddling ===")

game_folds: dict[int, set[str]] = defaultdict(set)
for fold in FOLDS:
    for rec in fold_data[fold]:
        game_folds[rec["game_id"]].add(fold)

straddling = {gid: folds for gid, folds in game_folds.items() if len(folds) > 1}
n_games_per_fold = {fold: len({r["game_id"] for r in fold_data[fold]}) for fold in FOLDS}
n_games_total = len(game_folds)

print(f"  Total distinct game_ids: {n_games_total}")
print(f"  Per fold: " + "  ".join(f"{f}={n_games_per_fold[f]}" for f in FOLDS))
print(f"  Games straddling >1 fold: {len(straddling)}")
if straddling:
    for gid, folds in straddling.items():
        print(f"    game_id={gid} in {sorted(folds)}")
else:
    print("  → official folds already respect game-level grouping (no straddling)")


# ── D0.5 — egocentric-projection baseline precursor ───────────────────────────

print("\n=== D0.5  Egocentric-projection baseline ===")

# On annotated subset (receiver != NOANNOTATION):
# detection_rate: receiver said Lie (False) given sender Lied (False)
# correct_trust_rate: receiver said Truth (True) given sender Truth (True)

n_sender_lie_total = 0
n_sender_lie_receiver_caught = 0   # receiver=False | sender=False
n_sender_truth_total = 0
n_sender_truth_receiver_trusted = 0  # receiver=True | sender=True

for fold in FOLDS:
    for rec in fold_data[fold]:
        for sl, rl in zip(rec["sender_labels"], rec["receiver_labels"]):
            if rl == NOANNOTATION:
                continue
            if sl is False:  # sender lied
                n_sender_lie_total += 1
                if rl is False:  # receiver caught it
                    n_sender_lie_receiver_caught += 1
            elif sl is True:  # sender truth
                n_sender_truth_total += 1
                if rl is True:  # receiver correctly trusted
                    n_sender_truth_receiver_trusted += 1

detection_rate = n_sender_lie_receiver_caught / n_sender_lie_total if n_sender_lie_total else float("nan")
correct_trust_rate = n_sender_truth_receiver_trusted / n_sender_truth_total if n_sender_truth_total else float("nan")

print(f"  Lie detection rate   (receiver=Lie  | sender=Lie):   "
      f"{n_sender_lie_receiver_caught}/{n_sender_lie_total} = {detection_rate:.4f}")
print(f"  Correct trust rate   (receiver=Truth| sender=Truth):  "
      f"{n_sender_truth_receiver_trusted}/{n_sender_truth_total} = {correct_trust_rate:.4f}")
print(f"  Under-detection gap (correct-trust − detection): {correct_trust_rate - detection_rate:.4f}")


# ── Build provenance ──────────────────────────────────────────────────────────

print("\n=== Writing provenance.json ===")

sys.path.insert(0, str(PROJECT_ROOT))
try:
    from gswm.tracking import write_provenance, init_run
    tracking_available = True
except ImportError:
    tracking_available = False

# Compute git revision of downloaded data (use HEAD of repo + note source)
import subprocess
try:
    git_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL
    ).decode().strip()
except Exception:
    git_sha = "unknown"

prov = {
    "task": "D0",
    "brief": "Diplomacy Data Inspection (D0)",
    "load_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "git_sha_repo": git_sha,
    "data_source": "GitHub:DenisPeskoff/2020_acl_diplomacy@master",
    "data_source_url": "https://github.com/DenisPeskoff/2020_acl_diplomacy/tree/master/data",
    "data_files": ["train.jsonl", "validation.jsonl", "test.jsonl"],
    "convokit_status": "NOT_USED — pymongo/OpenSSL incompatibility (convokit 4.1.1 on Python 3.10)",
    # Field names as they appear in loaded JSONL objects:
    "actual_field_names": {
        "sender_label_field": "sender_labels",
        "receiver_label_field": "receiver_labels",
        "sender_label_values": "bool True=truthful, False=lie",
        "receiver_label_values": "bool True=believed-truth, False=believed-lie, or string 'NOANNOTATION'",
        "grouping_key": "game_id",
        "conversation_index_field": "relative_message_index",
        "message_field": "messages",
        "speaker_field": "speakers",
        "receiver_field": "receivers",
    },
    "D0_1_integrity": {
        **{f"fold_{fold}": fold_stats[fold] for fold in FOLDS},
        "total": totals,
        "all_parallel_arrays_ok": all(
            fold_stats[f]["integrity_violations"] == 0 for f in FOLDS
        ),
    },
    "D0_2_labels": {
        fold: {
            k: v for k, v in label_data[fold].items()
        }
        for fold in list(FOLDS) + ["total"]
    },
    "D0_2_headline": {
        "annotated_receiver_subset_truth_frac": label_data["total"]["annotated_truth_frac"],
        "annotated_receiver_subset_lie_frac": label_data["total"]["annotated_lie_frac"],
        "annotated_receiver_subset_n": label_data["total"]["annotated_n"],
        "receiver_none_frac_total": label_data["total"]["receiver_none_frac"],
    },
    "D0_3_context": {
        "conversation_length_msgs": conv_stats,
        "prefix_length_msgs": prefix_stats,
        "n_target_messages_total": len(prefix_token_counts),
        "prefix_token_proxy_over_512": n_over_512,
        "prefix_token_proxy_over_4096": n_over_4096,
        "prefix_token_proxy_over_512_frac": n_over_512 / len(prefix_token_counts),
        "prefix_token_proxy_over_4096_frac": n_over_4096 / len(prefix_token_counts),
        "relative_message_index_consecutive_violations": bad_ordering,
        "note": "token counts are whitespace-split proxies; BPE will differ",
    },
    "D0_4_grouping": {
        "total_distinct_game_ids": n_games_total,
        "game_ids_per_fold": n_games_per_fold,
        "games_straddling_folds_n": len(straddling),
        "games_straddling_folds": {str(k): sorted(v) for k, v in straddling.items()},
        "fold_grouping_verdict": "CLEAN — no game_id straddles folds" if not straddling else "STRADDLE — see games_straddling_folds",
    },
    "D0_5_baseline_precursor": {
        "lie_detection_rate": detection_rate,
        "correct_trust_rate": correct_trust_rate,
        "under_detection_gap": correct_trust_rate - detection_rate,
        "n_sender_lie_annotated": n_sender_lie_total,
        "n_sender_truth_annotated": n_sender_truth_total,
        "n_sender_lie_caught": n_sender_lie_receiver_caught,
        "n_sender_truth_trusted": n_sender_truth_receiver_trusted,
    },
}

out_path = OUT_DIR / "provenance.json"
with open(out_path, "w") as f:
    json.dump(prov, f, indent=2)
print(f"  Written: {out_path}")

if tracking_available:
    try:
        run = init_run("diplomacy", "D0", config={"source": "github-jsonl"}, seed=0)
        write_provenance("diplomacy", prov, task="D0")
        if run is not None:
            run.finish()
            print("  W&B mirror: done")
        else:
            print("  W&B mirror: skipped (no credentials)")
    except Exception as e:
        print(f"  W&B mirror: failed ({e})")
else:
    print("  tracking module not available — provenance file only")

print("\nDone.")
