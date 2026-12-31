# 03 · Does thinking help on brain scans? (31 Dec 2026)

**Question:** on brain MRI/CT, is Qwen3-VL-4B-Thinking more accurate when it thinks than when it answers briefly?
A copy of Atique's test 013 (lung, PatternDistill) on brain scans, so the two can be compared. If thinking does not help,
cutting thinking tokens with memory has nothing to beat: one could just switch thinking off.

**Cells**
- `med29_brain_thinking_helps.py`: `STEP = "inspect"` (CPU) picks the cases, `"run"` (L4, resumable) answers them,
  `"report"` (CPU) gives accuracy, tokens and the tests.
- `med29b_export_inspect.py` (CPU): packs the saved answers with the radiologist's findings and small images for a
  private inspection page. The bundle stays on Drive (it has images).

**Method** (rules fixed before the run)
- Cases: still-public brain cases of FullView (Dec 2026), MRI only first, then CT and CT+MRI; 371 listed.
- Three versions with the same prompt (Atique's wording): **letter** (thinking off, letter only, ≤ 5 tokens),
  **short** (thinking off, two short steps, ≤ 1,000), **thinking** (thinking on, ≤ 8,192).
- Temperature 0.6, top-p 0.95, seed 0, ≤ 12,000 image tokens per case. No letter or cut off = wrong.
- "Thinking helps" only if ≥ 5 points above both short and letter, exact McNemar p < 0.05 (Holm).

**Result:** stopped by choice after **105 MRI-only cases** (18 test, 87 train), once the pattern was clear and the
supervisor's plan changed the priorities.

| Version | Right | Median tokens |
|---|---|---|
| letter | 49 / 105 (47%) | 2 |
| short | 46 / 105 (44%) | 236 |
| thinking | 50 / 105 (48%) | 1,134 |

- Thinking vs short: 7 cases only thinking got right, 3 only short (p = 0.34). Thinking vs letter: 7 vs 6 (p = 1.0).
- **Not shown:** thinking is no better than one letter, at about 500× the tokens. No thinking answer hit the limit.

**Inspection (first pass, automatic word rules, rough):**
- About 40% of thinking describes the images, but vaguely (arrows, guessed sequences); only 27% of those sentences name
  a brain region, 24% are hedged. In wrong cases it often "sees" what fits the history → many errors look like
  **perception** problems.
- Sentences repeated across cases are mostly scaffolding ("let's check the images again"). Medical reasoning repeats
  only when the same disease is an option again (ADEM, neurocysticercosis: 5 cases each). Only 4 correct diagnoses appear
  twice in 105 cases. Some restated facts are wrong, so memory must come only from correct traces.

**Files:** [`results/medical/brain_mri/03_does_thinking_help/answers_summary.csv`](../../../../results/medical/brain_mri/03_does_thinking_help/answers_summary.csv)
(one row per case: answers, right/wrong, tokens). Full answers with thinking: Drive `rot_med/brain_thinking/answers_qwen4b.jsonl`.
