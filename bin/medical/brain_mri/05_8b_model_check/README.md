# 05 · Is the 8B model good enough? (supervisor task 2, due 5 Jan 2027)

**Question:** without memory, does Qwen3-VL-8B-Thinking get at least **17 of 50** FullView training patients right? This
decides which model the main test uses. (8B scored 37.5% on Atique's 40 lung patients.)

This task is not brain-only: it uses patients from all body areas, as the main test will. It sits here because it is part
of the same plan as task 04.

**Cell:** `med31_8b_baseline.py`
- `STEP = "pick"` (CPU): chooses the 50 patients.
- `STEP = "run"` (A100 recommended, 2–3 h, resumable).
- `STEP = "report"` (CPU): right of 50 against the target of 17, tokens, token-limit runs, time per question, per body area.

**Method** (fixed before the run)
- 50 still-public **training** patients of FullView (Dec 2026), 5 from each of 10 body areas (breast, heart/vessels,
  brain/head, neck, spine, chest/lung, abdomen, pelvis/genital, bone/joint, other), area taken from the radiologist's
  findings, random order with seed 31. The experiment-02 patients are left out.
- Qwen3-VL-8B-Thinking, bf16, temperature 0.6, top-p 0.95, seed 0, 8,192 new tokens, ≤ 12,000 image tokens per case.
- Prompt as in experiment 02 ("Image k:" labels, history, options, "Final answer: <letter>").
- No letter, or cut off at the limit, counts as wrong.

**Done (31 Dec):** 50 patients picked, 5 per area, all still public. List on Drive: `rot_med/model_choice/cases_50_mixed.json`.

**Result (31 Dec):** **31 of 50 right (62%), well above the target of 17.** 95% interval about 48–74% (one seed, 50 patients).
Median 972 generated tokens, 2,831 prompt tokens, 54 s per question on an A100; 0 runs hit the token limit.

| Body area | Right | Body area | Right |
|---|---|---|---|
| heart/vessels | 5/5 | brain/head | 3/5 |
| bone/joint | 4/5 | chest/lung | 3/5 |
| breast | 4/5 | abdomen | 2/5 |
| spine | 4/5 | neck | 2/5 |
| | | pelvis/genital | 2/5 |
| | | other | 2/5 |

Per-area numbers are 5 patients each and only descriptive. The score is higher than 8B on Atique's 40 lung patients
(37.5%); possible reasons to check: different patients and body areas, a different prompt, one seed, and that public
radiology cases may have been seen in the model's training. The planned no-image runs in the main test would show how
much comes from the text alone.
