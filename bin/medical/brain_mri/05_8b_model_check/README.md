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

**Result:** to be added.
