# 05 · MedGemma 2 E4B comparison

**Question:** does a medical model (google/medgemma-2-E4B-it, thinking on) do better or think differently?

**Result:** MedGemma thought about **2.4× longer** than Qwen3-VL-4B on the same cases. Qwen3-VL-4B-Thinking stayed the
main model for the later experiments.

| File | What it does |
|---|---|
| `med9_medgemma2_checklist.py` | the same 10 checklist questions as 04 |
| `med10_medgemma2_diagnosis.py` | the same 6 diagnosis questions as 03 |
| `med11_medgemma2_memory_pancreas.py` | a first memory test on the pancreas patient |

MedGemma is gated: these cells need an `HF_TOKEN` stored as a Kaggle/Colab secret (never paste the token in code).

Results: [`results/medical/05_medgemma/`](../../../results/medical/05_medgemma/).
