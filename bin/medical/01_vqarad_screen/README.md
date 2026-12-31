# 01 · VQA-RAD screen

**Question:** do simple medical VQA questions make the model think long enough to be worth reusing?

**What was done:** load Qwen3-VL-4B-Thinking, pick VQA-RAD images that have many questions each (~7 short questions per
image), answer each once with no memory and record the thinking length.

**Result:** thinking was short, 100–700 tokens per question (max 1,540), and there were many perception errors.
Nothing to save. **No memory test was run on VQA-RAD.**

| File | What it does |
|---|---|
| `med1_setup_4b.py` | load the model, download VQA-RAD, pick images with many questions |
| `med2_screen_4b.py` | answer every picked question once, no memory, record thinking length |

Results were kept on Drive (`MyDrive/rot_med`) and are not in this repository.
