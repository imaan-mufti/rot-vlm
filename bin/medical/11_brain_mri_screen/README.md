# 11 · Brain MRI screen and the toxic/metabolic cluster

**Question:** narrow the domain to one modality and region (brain MRI) and find patients where the model is wrong and
thinks long, plus same-disease patients it gets right.

**What was done**
- `med25`: 25 random brain-MRI training patients (MRI only, ≤ 8 images), 1 run each. Train images are mostly not
  embedded in the dataset, so `get_images()` downloads them from `image_XX_path`.
- `med26`: all 37 toxic/metabolic brain-MRI patients (Wernicke, PRES, Leigh, drug toxicity, methanol, CO, …) × seeds 0
  and 1. Each patient is labelled **source** (right in both runs) or **target** (wrong in both runs).

**Result**
- Brain MRI screen: 12/25 right, median 1,956 tokens, 7/25 over 2,500. Right answers ~1,700 tokens, wrong ~2,350.
  Toxic/metabolic cases were wrong 6/7.
- Toxic/metabolic cluster: 44/74 runs right, median 1,388 tokens (right 1,204, wrong 1,924), 17/74 over 2,500.
- 20 sources and 13 targets; the best source → target pairs fed experiment 12.

| File | What it does |
|---|---|
| `med25_brain_mri_screen.py` | 25 random brain-MRI patients |
| `med26_toxmet_screen.py` | 37 toxic/metabolic patients × 2 seeds, source/target labels |

Results are on Drive: `MyDrive/rot_med/brain_mri/` (`screen_qwen4b.jsonl`, `toxmet_screen_qwen4b.jsonl`).
