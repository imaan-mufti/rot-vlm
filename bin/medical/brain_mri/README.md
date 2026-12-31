# Brain MRI work

All brain MRI tasks, one folder per task, numbered in the order they were done. Each folder holds its Colab cells and
a README (question, method, result). Result files are in
[`results/medical/brain_mri/`](../../../results/medical/brain_mri/) under the same folder name.

| # | Folder | Question | Result |
|---|---|---|---|
| 01 | [`01_finding_patients`](01_finding_patients/) | Find brain MRI patients the model gets wrong, with same-disease patients it gets right | 37 toxic/metabolic patients: 20 sources, 13 targets |
| 02 | [`02_same_disease_memory_pilot`](02_same_disease_memory_pilot/) | Does the model's own correct thinking about the same disease help a new patient? (memory inside the thinking) | 5/12 → 8/12 (also with names hidden); placebo 2/12, other disease 1/12. 19 of 48 runs with added text looped. 4 patients |
| 03 | [`03_does_thinking_help`](03_does_thinking_help/) | Does thinking help on brain scans? (Atique's test 013, on brain) | 105 cases: letter 47%, short 44%, thinking 48%. Not shown |
| 04 | [`04_memory_in_prompt`](04_memory_in_prompt/) | Does the looping stop when the memory goes in the prompt? (supervisor task 1) | **Yes: 0/36 token-limit runs** (was 12/36). Same 9/9, masked 9/9 vs none 5/9; 3 patients |
| 05 | [`05_8b_model_check`](05_8b_model_check/) | Is the 8B model good enough (≥ 17 of 50) for the main test? (supervisor task 2) | **Yes: 31/50 (62%)**, 0 token-limit runs, 54 s per question |

**Dataset:** 01–02 used the old MedThinkVQA release. From 03 on: MedThinkVQA-FullView, **December 2026 release**
(2,917 train / 552 test). Scores from the two releases cannot be compared. Withdrawn cases never go into a final memory bank.

## Plan to 5 January (supervisor)

- **Imaan:** task 04 (36 runs; "looping mostly stopped" if 3 or fewer hit the token limit) and task 05 (8B, 50 patients
  from all body areas).
- **Atique:** count test patients with memory for at least 3 of their 5 options; in his 200 cases, compare right vs
  wrong disease retrieved.
- **Decision on 5 January:** continue only if the looping mostly stops, memory helps when the disease is right, and enough
  patients qualify. Main test by 31 January; MICCAI paper due 25 February.

## Naming

- Task folders: `NN_what_it_tests`, numbered in the order they were done.
- Cells: `medNN_short_name.py`, run in Colab. The `STEP = ...` line at the top chooses what a cell does.
- Results: the same folder name under `results/medical/brain_mri/`. No images or case text in this public repo
  (MedThinkVQA is CC BY-NC-SA).
