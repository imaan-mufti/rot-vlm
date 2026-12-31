# Results

## Thesis I (physics images)

Run logs are written by the scripts in `bin/` to `rot_onebyone/` (and copied to Google Drive). Copy them here to
version them with the code. One JSON object per line, per run.

| File | Written by | Contents |
|---|---|---|
| `magnet_family_8b.json` | 01 | baseline runs of the ten magnet questions F0–F9 |
| `magnet_reuse_8b.jsonl`, `magnet_reuse_F4_8b.jsonl`, ... | 03–05, 08–13 | single-image reuse runs (memory, placement, seed) |
| `multi_setup_8b.json` | 14 | the seven images: prompts, gold answers, warm-up questions and donor traces |
| `multi_8b.jsonl` | 14–17 | multi-image runs: none, short notes, full traces, RoT, RoT+TI, all-traces ablation |

Main fields: `cond`, `seed`, `target` or `img`, `memory`, `memory_tokens` (added input), `total_tokens` (generated),
`finished`, `answer`, `thinking`, `correct` (strict parser, finished runs only).

## Medical experiments

`medical/` holds the run files of the medical experiments, in folders named like the code folders in
[`bin/medical/`](../bin/medical/). Experiments 01, 02, 09, 10 and 11 kept their results on Google Drive
(`MyDrive/rot_med/`); their READMEs give the exact paths.

| Folder | Files |
|---|---|
| `03_medthinkvqa_screen/` | `screen_medthink_4b.jsonl`, `summary_screening_medthink.csv` |
| `04_warmup_wording/` | `checklist_4b.jsonl` |
| `05_medgemma/` | `checklist_medgemma2.jsonl`, `diagnosis_medgemma2.jsonl` |
| `06_pancreas_memory/` | `warmups_qwen4b.jsonl`, `memory_test_qwen4b.jsonl`, `gold_traces.txt`, `summary_pancreas.csv` |
| `07_kidney_memory/` | `warmups_qwen4b.jsonl`, `baseline_qwen4b.jsonl`, `memory_test_qwen4b.jsonl`, `summary_kidney.csv` |
| `08_where_thinking_goes/` | `token_share.json` |
| `brain_mri/02_same_disease_memory_pilot/` | `memory_pilot_qwen4b.jsonl` (60 runs, with memory text and full thinking), `pilot_memories.json`, `summary.csv` |
| `brain_mri/03_does_thinking_help/` | `answers_summary.csv` (105 brain MRI cases: letter, short, thinking answers and tokens) |
| `brain_mri/04_memory_in_prompt/` | `memory_prompt_qwen4b.jsonl` (36 runs, memory in the prompt, with full thinking), `summary.csv` |
| `brain_mri/05_8b_model_check/` | filled in when the run finishes |

Run records hold `thinking`, `answer`, `pred`, `right`, token counts and (from experiment 12) the inserted `memory` and
`waits`. No images are stored.
