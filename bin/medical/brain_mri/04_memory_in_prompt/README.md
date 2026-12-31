# 04 · Memory in the prompt instead of the thinking (supervisor task 1, due 5 Jan 2027)

**Question:** in [`02_same_disease_memory_pilot`](../02_same_disease_memory_pilot/) the memory was written inside the
model's thinking (`<think>`), and many runs with added text looped to the token limit. Does the looping stop when the same
memory is put in the normal prompt, and does the benefit stay?

**Cell:** `med30_prompt_memory.py`
- `STEP = "check"` (CPU): are the patients still in FullView (Dec 2026)?
- `STEP = "sources"` (CPU): are the past patients the memories came from still in FullView?
- `STEP = "run"` (L4, about 1 h, resumable): the 36 runs.
- `STEP = "report"` (CPU): per patient, right answers, tokens and token-limit runs, next to experiment 02.

**Method** (fixed before the run, agreed with the supervisor on 31 Dec)
- Patients: 17237 (PRES), 19318 (Wernicke), 14484 (metronidazole). 6816 is withdrawn and is **not** replaced, because a
  new patient would have no old results to compare with.
- Conditions with added text: same, masked, other_family, placebo; seeds 0, 1, 2 → 3 × 4 × 3 = **36 runs**.
  The "none" runs from experiment 02 are reused.
- Everything else as in experiment 02: same memory text, same images (old release), Qwen3-VL-4B-Thinking, temperature
  0.6, top-p 0.95, 8,192 new tokens. **Only change:** the memory sits in the user's message, after the history and before
  the question, and the thinking starts empty.
- **Rule:** "looping has mostly stopped" if 3 or fewer of the 36 runs hit the token limit (it was 12 of these 36 before).
  With 3 patients this test is about looping; it cannot prove that memory helps.

**Checks done (31 Dec):** the 3 patients are still public. Of the 11 past patients behind the memories, 5 are withdrawn
(4664, 8656, 9584, 11799, 12309); only the Wernicke memory uses their text. The text is kept the same for this repeat.

**Files:** [`results/medical/brain_mri/04_memory_in_prompt/`](../../../../results/medical/brain_mri/04_memory_in_prompt/) (all 36 runs with thinking, and a summary CSV).

**Result (31 Dec):** **looping stopped: 0 of 36 runs hit the token limit** (12 of 36 with the memory inside the thinking).
Patients loaded from the old release, so the images match experiment 02.

| Condition (3 patients, 9 runs) | Inside the thinking (02) | In the prompt (04) |
|---|---|---|
| none | 5/9 right, 2,282 tok, 0 limit | (same runs) |
| same | 6/9, 3,013 tok, 3 limit | **9/9, 1,030 tok, 0 limit** |
| masked | 8/9, 1,739 tok, 1 limit | **9/9, 945 tok, 0 limit** |
| other_family | 1/9, 3,685 tok, 3 limit | 3/9, 1,778 tok, 0 limit |
| placebo | 2/9, 8,192 tok, 5 limit | 7/9, 2,222 tok, 0 limit |

(median generated tokens)

| Patient | none | same | masked | other_family | placebo |
|---|---|---|---|---|---|
| 17237 PRES | 0/3 | 3/3 | 3/3 | 3/3 | 2/3 |
| 19318 Wernicke | 3/3 | 3/3 | 3/3 | 0/3 | 2/3 |
| 14484 metronidazole | 2/3 | 3/3 | 3/3 | 0/3 | 3/3 |

- Same-disease memory, with or without names, was right in all 9 runs with about half the thinking tokens of no memory.
- Wrong-disease memory made 19318 and 14484 wrong in every run (always the same wrong letter).
- For 17237 every condition improved, even other_family and placebo, so there the gain may come from any added text.
- With 3 patients this shows the looping stopped; it cannot prove that memory helps.
