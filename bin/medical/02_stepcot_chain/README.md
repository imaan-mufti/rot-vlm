# 02 · Step-CoT: a 7-question diagnostic chain

**Question:** each Step-CoT chest X-ray comes with 7 questions that build on each other (opacity → distribution →
pattern → location → morphology → secondary signs → diagnosis). Does the model's own reasoning on Steps 1–6 help on
Step 7?

**Result:** the model got Steps 2–3 wrong in every run, so its own memory gave **0/6** on the diagnosis. The "gold"
memory gave 4/6, but only through **leakage**: it contained the word "Nodule", which was the answer. Rejected: memory is
useless when the warm-ups are wrong.

| File | What it does |
|---|---|
| `med3_stepcot_screen_4b.py` | screen the 7-step chains |
| `med4_step7_memory_4b.py` | memory of Steps 1–6 for Step 7 (none / own / gold), 2 seeds |
