# 06 · Pancreas patient: same-image memory

**Patient:** case10728, haemorrhagic pancreatic pseudocyst (gold E).

**What was done:** warm-up questions W1–W6 about visible facts × 3 seeds, then the diagnosis with memory inside `<think>`.

**Result: 0/3 in every condition**, even with the expert's findings as memory. The model cannot see the deciding
evidence (where the collection sits, what enhances).

| Memory (`<think>`) | Correct | Answers | Median total tokens |
|---|---|---|---|
| none | 0/3 | D D D | 3,386 |
| own thinking (warm-ups it got right) | 0/3 | D D D | 3,622 |
| expert findings | 0/3 | D D A | 6,164 |

Warm-ups: 4 right, 3 partly right, 11 wrong out of 18. W1 (location), W2 (solid or fluid) and W4 (what enhances) were
wrong in every run. **Lesson: reuse needs evidence the model can actually see.**

| File | What it does |
|---|---|
| `med12_qwen_warmups_pancreas.py` | warm-ups W1–W6 × 3 seeds |
| `med13_qwen_memory_pancreas.py` | memory test: none / own_correct / gold_findings |

Results: [`results/medical/06_pancreas_memory/`](../../../results/medical/06_pancreas_memory/).
