# Run settings

Every reported number should be traceable to one row of this file. When a setting changes, add a new version instead of
editing an old one.

## Medical experiments

| Setting | v1: experiments 01–11 | v2: experiment 12 onward |
|---|---|---|
| Model | Qwen/Qwen3-VL-4B-Thinking, float16 | same |
| Sampling | `do_sample=True`, model's default generation config (temperature not set) | temperature 0.6, top-p 0.95 |
| Seeds | 0, 1 (some cells 0–5) | 0, 1, 2 (`torch.manual_seed` before each run) |
| Max new tokens | 8,192 | 8,192 |
| Images | full size, labelled "Image 1:", "Image 2:"… (MedXpertQA: "Figure A:"…) | labelled "Image k:", shrunk so a case stays under ~12,000 image tokens |
| Prompt | history + options + "End with one line: 'Final answer: <letter>'" | same |
| Answer parser | strict `final answer: X` regex (last match; "Benztropine" is not read as B) | same |
| Run that hits the cap | counts as wrong | same |
| Dataset | MedThinkVQA, first release | same (FullView not yet used) |
| Hardware | Kaggle T4 / Colab T4 or L4 | Colab T4 / L4 |

Strict parser:

```python
re.findall(r"final answer\s*[:：]?\s*\**\s*[<\(\[]?\s*([A-E])\s*[\)\]>]?\s*(?:[.\s*]|$)", text, flags=re.I)
```


## Thesis I (physics images)

Qwen3-VL-8B-Thinking (also 4B in Section 8.6), fixed seeds, cap 12,288 generated tokens, strict parser in
`src/scoring.py`. See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).
