# 09 · Cross-patient memory: procedure vs facts (23 Dec 2026)

**Question:** after the 19 Dec supervisor meeting the goal became memory that transfers to a **new patient**. Does a
reusable *procedure* ("look at the images first, then check each option") help other patients?

**What was done:** 11 MedThinkVQA test patients chosen at different "distances" from the kidney case. No-memory baseline
(2 seeds), then 4 memory conditions (88 runs): own procedure sentences (6), one step ("First, let's look at the images."),
a written instruction in the prompt, and the kidney patient's facts.

| Condition | Wrong → right | Right stayed right | Median tokens |
|---|---|---|---|
| none | 0/14 | 8/8 | 913 |
| own procedure | 1/14 | 6/8 | 1,614 |
| one step | 0/14 | 8/8 | 1,773 |
| instruction | 0/14 | 7/8 | 1,612 |
| kidney facts | 0/14 | 5/8 | 1,918 |

**Lessons:** 5 of 7 wrong answers came from following the clinical history (e.g. prior colon cancer → metastasis), so
the bottleneck is **knowledge or perception, not procedure**. Procedure memory made thinking longer; another patient's
facts hurt.

The cells (med20, med21a, med21b) were run as inline Colab cells and are **not in the repository yet**. Results are on
Drive: `MyDrive/rot_med/transfer/` (`baseline_qwen4b.jsonl`, `memtest_qwen4b.jsonl`, `procedure_candidates.json`).
