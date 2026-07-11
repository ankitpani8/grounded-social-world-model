# D0 — Diplomacy Corpus Inspection

**Source:** GitHub: DenisPeskoff/2020_acl_diplomacy @ master (Peskov et al., ACL 2020)
**Folds:** train.jsonl / validation.jsonl / test.jsonl
**ConvoKit:** NOT USED — pymongo/OpenSSL incompatibility (4.1.1 on Python 3.10); GitHub JSONL used instead.

Label encoding in loaded data: `sender_labels` and `receiver_labels` are Python bools
(`True` = truthful/believed-truth, `False` = lie/believed-lie); receiver also uses string `"NOANNOTATION"`.

---

## D0.1 — Corpus counts

| Fold       | Games | Conversations | Messages | Speakers |
|------------|------:|-------------:|--------:|--------:|
| train      | 9     | 189          | 13 132  | 7       |
| validation | 1     | 21           | 1 416   | 7       |
| test       | 2     | 42           | 2 741   | 7       |
| **Total**  | **12**| **252**      |**17 289**| **7**  |

All parallel arrays length-matched (zero integrity violations).

---

## D0.2 — Label coverage & imbalance

### Sender intent (all messages)

| Fold       | Truth N | Truth % | Lie N | Lie % |
|------------|--------:|--------:|------:|------:|
| train      | 12 541  | 95.5 %  | 591   | 4.5 % |
| validation | 1 360   | 96.0 %  | 56    | 4.0 % |
| test       | 2 501   | 91.2 %  | 240   | 8.8 % |
| **Total**  | **16 402** | **94.9 %** | **887** | **5.1 %** |

### Receiver annotation coverage

| Fold       | Truth N | Lie N | NOANNOTATION N | None % |
|------------|--------:|------:|---------------:|-------:|
| train      | 11 459  | 566   | 1 107          | 8.4 %  |
| validation | 1 236   | 47    | 133            | 9.4 %  |
| test       | 2 310   | 165   | 266            | 9.7 %  |
| **Total**  | **15 005** | **778** | **1 506**   | **8.7 %** |

### **HEADLINE — receiver-annotated subset Truth/Lie split (n = 15 783)**

| Label | N      | Fraction |
|-------|-------:|---------:|
| Truth (believed truth) | 15 005 | **95.1 %** |
| Lie (believed lie)     | 778    | **4.9 %**  |

Severe class imbalance. Majority-class baseline = 95.1 %.

### 2×2 quadrant distribution (both labels non-None, n = 15 783)

| Quadrant       | Sender | Receiver | N      | %      |
|----------------|--------|----------|-------:|-------:|
| Straightforward | Truth  | Truth    | 14 314 | 90.7 % |
| Cassandra       | Truth  | Lie      | 667    | 4.2 %  |
| Caught          | Lie    | Lie      | 111    | 0.7 %  |
| Deceived        | Lie    | Truth    | 691    | 4.4 %  |

The **divergence set** for second-order probing = Caught + Deceived = 802 messages (5.1 %).

---

## D0.3 — Causal-context feasibility

| Stat   | Conv length (msgs) | Prefix length (msgs) |
|--------|-----------------:|-------------------:|
| min    | 0                | 1                  |
| median | 29.0             | 66.0               |
| mean   | 68.6             | 114.7              |
| p90    | 154.6            | 308.0              |
| max    | 675              | 675                |

Note: one conversation has 0 messages (likely a dyadic pair with no recorded exchange).

**Token-proxy cap analysis** (whitespace-split; BPE counts will differ):

| Cap     | Prefixes exceeding | Fraction |
|---------|-----------------:|--------:|
| 512 ws-tokens  | 12 791 / 17 289 | 74.0 % |
| 4 096 ws-tokens| 2 876 / 17 289  | 16.6 % |

`relative_message_index` is consecutive within every conversation (0 violations).
Conversation membership is recoverable from (`game_id`, `speakers[0]`, `receivers[0]`).

---

## D0.4 — Grouping / fold integrity

12 distinct `game_id` values across all folds. **Zero games straddle folds.**
Official folds already respect game-level grouping — safe to inherit directly.

| Fold       | Distinct games |
|------------|-------------:|
| train      | 9            |
| validation | 1            |
| test       | 2            |

---

## D0.5 — Egocentric-projection baseline precursor

On the receiver-annotated subset:

| Rate | Numerator / Denominator | Value |
|------|------------------------|------:|
| Lie detection rate (receiver=Lie \| sender=Lie) | 111 / 802 | **13.8 %** |
| Correct trust rate (receiver=Truth \| sender=Truth) | 14 314 / 14 981 | **95.6 %** |
| Under-detection gap | — | **81.7 pp** |

Receivers are almost entirely credulous — they believe the sender 95.6 % of the time on truths,
but catch only 13.8 % of lies. The huge under-detection gap is the "receivers under-detect lies"
baseline signal for the project.
