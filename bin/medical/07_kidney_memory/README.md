# 07 · Kidney patient: same-image memory and the RoT graph

**Patient:** case10225, renal lymphoma (gold A). Without memory the model always picks pyelonephritis.

**Method**
1. **Warm-ups** K1–K5 about visible facts (several lesions? both kidneys? darker after contrast? solid or fluid?
   wedge-shaped?), 3 runs each, graded by hand against the expert findings.
2. **Memory inside `<think>`:** "Earlier, I examined these same images and worked out:" + steps + bridge: *"Those are
   facts I already worked out correctly about these same images, so I will use them directly instead of recomputing
   them. This question is different, so I only need to work out what is still missing. First,"*
3. **Graph retrieval (med19):** steps = sentences of correct warm-up runs (Thesis I filters + a diagnosis-name filter);
   all-MiniLM-L6-v2 embeddings; edges = next-step plus same-meaning ((cos+1)/2 ≥ 0.85 and the same key words); Walk F
   (flow bonus 0.1, repeat penalty 0.25, ≤ 2 steps in a row per run, 8 steps). Only finding-steps kept (46 of 95).

**Result**

| Memory | Where | Correct | Answers (seed 0–5) | Median total tokens |
|---|---|---|---|---|
| none | – | 0/6 | C C C C C D | 1,332 |
| own thinking (keyword filter) | `<think>` | 4/6 | A D A B A A | 2,249 |
| expert findings | `<think>` | 4/6 | A A A C A D | 1,330 |
| **RoT graph, Walk F** | `<think>` | **4/6** | C A A D A A | 3,057 |
| RoT graph, query without options | `<think>` | 3/3 | A A A | 3,563 |
| own thinking | prompt | 2/3 | D A A | 3,290 |
| expert findings | prompt | 3/3 | A A A | 1,258 |
| own thinking without the K5 "wedge" lines | `<think>` | 1/3 | B A C | 1,674 |

Total = memory + generated tokens. One patient, 6 runs: 4/6 vs 0/6 gives Fisher p ≈ 0.06, so promising, not proven.
The graph memory was correct but **incomplete** (2 of 5 deciding facts) and raised the token cost; complete memory gave
right answers as low as 424 tokens.

| File | What it does |
|---|---|
| `med14_qwen_kidney_warmups.py` | warm-ups K1–K5 × 3 seeds + no-memory baseline |
| `med15_qwen_kidney_memory.py` | memory test: own thinking / expert findings |
| `med16_qwen_kidney_prompt.py` | memory in the prompt instead of `<think>` |
| `med17_qwen_kidney_nowedge.py` | own memory without the K5 lines |
| `med18_qwen_kidney_confident.py` | confident-sentence filter (printed, **not run**) |
| `med19_qwen_kidney_graph.py`, `med19b_graph_check.py`, `med19c_graph_run.py` | thought graph + Walk F, diagnostics, GPU runs |
| `med19d_graph_noside.py` | graph memory without one-side lines (**not run**) |

Cells after med12 share one session (`gen_labeled`, `FINAL`, `load`, …); each header says what it depends on.
The memory **text** was not saved with these runs; the cells rebuild it with the same selection code.

Results: [`results/medical/07_kidney_memory/`](../../../results/medical/07_kidney_memory/). Trace viewer (private):
claude.ai artifact "Kidney case traces".
