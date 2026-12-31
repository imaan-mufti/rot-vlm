# 04 · Warm-up question wording

**Question:** how should small "warm-up" questions about the scans be worded so the model's answers are usable as
memory?

- `med7_warmup_v2.py`: the old warm-up ("Describe the key ABNORMAL findings") made the model invent abnormalities. The
  new one adds the clinical history and asks what the image shows.
- `med8_checklist_warmups.py`: checklist warm-ups on the two long, wrong cases. In its diagnosis thinking the model
  looped between two options because it was missing one image fact, so each warm-up asks for exactly that fact.

Results: [`results/medical/04_warmup_wording/checklist_4b.jsonl`](../../../results/medical/04_warmup_wording/).
