# 03 · MedThinkVQA screen

**Question:** is MedThinkVQA (Eurorad cases: several scans + clinical history + a 5-option diagnosis) hard enough for
long thinking?

**Result:** yes. On 6 patients the median was **2,590 thinking tokens**, with 2/6 correct. Chosen as the main dataset.

| File | What it does |
|---|---|
| `med5_medthink_inspect.py` | print the dataset's real field names and one example (CPU) |
| `med6_medthink_screen_4b.py` | diagnosis + per-image questions on 6 patients, no memory |

Results: [`results/medical/03_medthinkvqa_screen/`](../../../results/medical/03_medthinkvqa_screen/)
(`screen_medthink_4b.jsonl`, `summary_screening_medthink.csv`).
