# 10 · MedXpertQA MM screen

**Question:** MedXpertQA MM had the longest thinking in a 5-dataset screen (median ~2,150 tokens, 47% of runs over
2,500). Is it a better dataset?

**What was done:** 30 MedXpertQA MM questions with the figures labelled "Figure A:", "Figure B:"… as in the question
text, with images vs text only (`med23`); then Qwen3-VL-8B-Thinking on 10 of them (`med24`).

**Result** (18 of 30 finished before stopping): with images 2/18, text only 4/18, so the images seemed to hurt.
8B vs 4B on the same 10: **both 1/10**; 8B thought less (median 1,647 vs 3,218 tokens; waits 14 vs 38).
**Dropped**: accuracy is too low for either model to produce correct memory.

| File | What it does |
|---|---|
| `med23_medxpert_screen.py` | 30 questions, figure labels, with vs without images |
| `med24_medxpert_8b.py` | the 8B model on 10 of them (restart the session first) |

Results are on Drive: `MyDrive/rot_med/medxpert/` (`screen_labels_qwen4b.jsonl`, `screen_8b.jsonl`).
