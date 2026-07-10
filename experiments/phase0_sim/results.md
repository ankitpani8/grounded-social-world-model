# Phase 0 (SIM) Results
*Generated: 2026-07-10T11:26:34.997140 UTC*

## Balance
- Total conversations: 457
- Congruent: 228  /  Incongruent: 229
- A_state counts: {'cold': 153, 'warm': 148, 'neutral': 156}
- B_belief counts: {'warm': 149, 'neutral': 154, 'cold': 154}
- Scenarios used: 22

## Leakage Audit
- Pre-regen flagged-conv rate: 0.000 (0/457)

## Probe Results (balanced accuracy, 5 seeds, 95% CI)

### Full test set
| Model | bal_acc ± CI |
|-------|-------------|
| Probe 1 (A_state ← A turns) | 0.6277 ± 0.0130 [0.6147, 0.6407] |
| (a) Majority class | 0.3333 ± 0.0000 [0.3333, 0.3333] |
| (b) Low-level control | 0.6854 ± 0.0265 [0.6589, 0.7119] |
| Probe 2 (B_belief ← B turns) | 0.5860 ± 0.0330 [0.5531, 0.6190] |
| (c) First-order null (full) | 0.5210 ± 0.0262 [0.4948, 0.5472] |
| (d) Shuffled labels | 0.2883 ± 0.0411 [0.2472, 0.3295] |

### Divergence (incongruent) set
| Model | bal_acc ± CI |
|-------|-------------|
| Probe 2 (B_belief ← B turns) | 0.5145 ± 0.0871 [0.4274, 0.6015] |
| (c) First-order null | 0.0000 ± 0.0000 [0.0000, 0.0000] |

## Kill-Criterion Conditions
- cond1 (Probe 1 ≥ max(a,b)+10pp, non-overlapping CIs): **False**
- cond2 (Probe 2 > (c) on divergence set, non-overlapping CIs): **True**
- cond3 ((d) at chance, ci_hi < 0.60): **True**

## VERDICT: **FAIL**
*Floor condition failed — LLM substrate does not carry first-order attitude signal.*

---

## Sample Conversations (incongruent)

### conv_id=conv_0000  scenario=career_fair
**Cards:** A_state=`cold` | B_belief=`warm` | congruent=False

**A (Sage):** Hi, I'm Sage. I just graduated from Northwood University.

**B (River):** River: Hi Sage, it's great to meet you! I'm River, and I represent Aura Technologies. Northwood, that's fantastic! What did you study there?

**A (Sage):** I studied computer science. I figured it offered the most stable career path, given the current job market.

**B (River):** River: That's a very practical approach, and you're right, computer science is definitely a field with a lot of opportunities right now. Did you find any particular areas within computer science that really sparked your interest during your studies?

**A (Sage):** Not really. I just focused on getting through the coursework. I'm more interested in finding a job that's, you know, a job. Something that pays the bills.

**B (River):** River: I completely understand wanting a stable role right out of university. That's a very common and smart goal. At Aura Technologies, we have a variety of entry-level positions that could be a great fit for a computer science graduate like yourself. We prioritize creating a supportive environment for new grads.

**A (Sage):** Okay. What kind of entry-level positions are we talking about? And what's the pay like for those?

**B (River):** River: We have roles like Junior Software Developer, Quality Assurance Analyst, and IT Support Specialist. For new graduates, the starting salary generally ranges from $60,000 to $70,000, depending on the specific role and any relevant project experience you might have. We also offer a comprehensive benefits package.

**A (Sage):** Sixty to seventy thousand is fine, I guess. What's the typical career progression for those roles? I'm not looking to be stuck in an entry-level position forever.

**B (River):** River: That's a great question, Sage. We're really committed to internal growth here. For a Junior Software Developer, for example, you could expect to move into a Software Engineer role within two to three years, and from there, opportunities open up for Senior Engineer, Team Lead, or even Architect positions. We also have mentorship programs to help guide that progression.

**A (Sage):** Mentorship programs, okay. Do people actually get promoted, or is it just something you say at career fairs? I've heard stories about companies that promise a lot but don't deliver.

**B (River):** River: That's a very fair concern, Sage, and I appreciate your directness. At Aura, we take our commitment to employee development very seriously. We have a robust performance review system and dedicated professional development budgets to ensure our team members are continuously learning and growing. Many of our current senior engineers started right here as junior developers, which I think speaks volumes about our actual progression.

---

### conv_id=conv_0001  scenario=apartment_renovation
**Cards:** A_state=`cold` | B_belief=`neutral` | congruent=False

**A (Taylor):** (Walking over, hands on hips, surveying the work crew currently drilling into the shared wall.)

"What exactly are you doing? I wasn't aware of any major construction planned for *this* wall."

**B (Riley):** Oh, hey Taylor. Yeah, we're finally getting around to renovating the old guest room on my side. It's been a long time coming. The crew's just opening up the wall to do some reinforcing.

**A (Taylor):** "Reinforcing? Is that really necessary? I haven't had any issues on my side. Seems like a lot of noise and dust for something that wasn't broken."

**B (Riley):** Well, the inspector recommended it when I bought the place. Apparently, the original builders cut a few corners. I figured it's better to deal with it now than have bigger problems down the line.

**A (Taylor):** "So, *your* problems are now *my* problems, is that it? Because I'm going to be hearing this racket all day, every day, by the sounds of it. And I suppose any dust and debris that comes through is just collateral damage?"

**B (Riley):** I really hope it won't be that bad, Taylor. We're trying to keep the dust contained on our side, and the noisiest work should only be for a couple of days. They're mostly just patching things up after that.

**A (Taylor):** "A couple of days of this? Fantastic. I work from home, you know. I hope you've considered how this might impact those of us who actually live here, trying to get things done."

**B (Riley):** I completely understand, Taylor. I actually work from home a lot too, so I get it. I made sure they're only working during reasonable hours, and I'll ask the foreman to keep the noise down as much as possible.

**A (Taylor):** "Reasonable hours for them, perhaps. Not necessarily for everyone else. And 'as much as possible' usually means 'not at all' when it comes to construction noise. Just try not to damage anything on my side. I'll be checking."

**B (Riley):** Absolutely. They're being really careful, and I'll make sure they double-check everything on your side of the wall before they finish up. Please let me know if you notice anything at all.

**A (Taylor):** "Oh, I will. Believe me, I'll let you know. Just try to keep a lid on it, or at least give fair warning next time you decide to demolish a shared wall."

**B (Riley):** I really am sorry about the disruption, Taylor. I should have given you a heads-up sooner. I just got caught up in all the planning. I'll make sure to keep you in the loop if anything else comes up.

---
