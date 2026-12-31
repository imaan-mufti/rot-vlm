# MED STEP 24 (Qwen3-VL-8B-Thinking, Colab L4): is MedXpertQA too hard for 4B, or for any small model?
# Same 10 questions as the 4B screen (with pictures, "Figure A:" labels, same prompt, seed 0, cap 8192).
# Standalone: run after Runtime -> Restart session, so the 4B model is not taking GPU memory.
# RUN=False: CPU check (pictures found, 4B results to compare). RUN=True: ~10 runs, about 1 h on an L4 (~2 units).
import os, re, json, time, zipfile, statistics as st
RUN = False
MODEL_ID, SEED, CAP = "Qwen/Qwen3-VL-8B-Thinking", 0, 8192
from google.colab import drive; drive.mount("/content/drive")
D = "/content/drive/MyDrive/rot_med/medxpert"; os.makedirs(D, exist_ok=True)
OUT8 = f"{D}/screen_8b.jsonl"; OUT4 = f"{D}/screen_labels_qwen4b.jsonl"
IMG_DIR = "/content/medxpertqa_images"
def load(f): return [json.loads(l) for l in open(f)] if os.path.exists(f) else []

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
ds = load_dataset("TsinghuaC3I/MedXpertQA", name="MM", split="test")
by_id = {r["id"]: r for r in ds}
IDS = ["MM-795", "MM-1468", "MM-478", "MM-807", "MM-1505", "MM-1279", "MM-1143", "MM-1432", "MM-83", "MM-1956"]
need = {os.path.basename(f) for i in IDS for f in by_id[i]["images"]}
if need - {f for _, _, fs in os.walk(IMG_DIR) for f in fs}:
    with zipfile.ZipFile(hf_hub_download("TsinghuaC3I/MedXpertQA", "images.zip", repo_type="dataset")) as z:
        for m in z.namelist():
            if os.path.basename(m) in need: z.extract(m, IMG_DIR)
paths = {f: os.path.join(r, f) for r, _, fs in os.walk(IMG_DIR) for f in fs}

def fig_label(fname, k):
    m = re.search(r"-([a-z])\.\w+$", fname, re.I)
    return f"Figure {m.group(1).upper()}" if m else f"Figure {chr(65 + k)}"
def letter(t):
    m = re.findall(r"final answer\s*[:：]?\s*\**\s*[<\(\[]?\s*([A-E])\s*[\)\]>]?\s*(?:[.\s*]|$)", t, flags=re.I)
    return m[-1].upper() if m else ""
WAIT = re.compile(r"\b(?:wait|hmm|hold on|let me (?:re)?check|let's double[- ]check)\b", re.I)
r4 = {r["id"]: r for r in load(OUT4) if r["with_images"]}
print(f"pictures found: {sum(f in paths for i in IDS for f in by_id[i]['images'])}/{sum(len(by_id[i]['images']) for i in IDS)}")
print("4B results on these 10 (with pictures):", {i: (r4[i]["pred"] or "?", r4[i]["gold"], r4[i]["total_tokens"]) for i in IDS if i in r4})

if RUN:
    import torch
    from transformers import AutoProcessor
    try: from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError: from transformers import AutoModelForMultimodalLM as AutoVLM
    processor8 = AutoProcessor.from_pretrained(MODEL_ID)
    model8 = AutoVLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="auto").eval()
    print(f"8B loaded | GPU memory used: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    done = {x["id"] for x in load(OUT8)}
    for i in IDS:
        if i in done: continue
        r = by_id[i]; content, imgs = [], []
        for k, f in enumerate(r["images"]):
            content += [{"type": "text", "text": fig_label(f, k) + ":"}, {"type": "image"}]
            imgs.append(Image.open(paths[f]).convert("RGB"))
        content.append({"type": "text", "text": r["question"].strip() + "\n\nEnd with one line: 'Final answer: <letter>'."})
        text = processor8.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        inputs = processor8(text=[text], images=imgs, return_tensors="pt").to(model8.device)
        torch.manual_seed(SEED); t0 = time.time()
        with torch.no_grad(): out = model8.generate(**inputs, max_new_tokens=CAP, do_sample=True)
        g = out[0][inputs["input_ids"].shape[-1]:]; dec = processor8.decode(g, skip_special_tokens=False)
        for t in ["<|im_end|>", "<|endoftext|>", "<think>"]: dec = dec.replace(t, "")
        th, ans = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
        pred = letter(ans) or letter(th[-400:])
        rec = {"id": i, "model": "8B", "with_images": True, "seed": SEED, "gold": r["label"], "pred": pred, "right": pred == r["label"],
               "total_tokens": int(g.shape[0]), "finished": bool(g.shape[0] < CAP), "waits": len(WAIT.findall(th)),
               "seconds": round(time.time() - t0, 1), "thinking": th.strip(), "answer": ans.strip()}
        with open(OUT8, "a") as f: f.write(json.dumps(rec) + "\n")
        print(f"{i:8s} 8B | {rec['total_tokens']:>5} tok | waits {rec['waits']:>3} | pred {pred or '?'} gold {r['label']} "
              f"{'right' if rec['right'] else 'WRONG'}{'' if rec['finished'] else ' | CAP HIT'} ({rec['seconds']}s)")
        del inputs, out; torch.cuda.empty_cache()

    r8 = {r["id"]: r for r in load(OUT8)}
    both = [i for i in IDS if i in r8 and i in r4]
    print(f"\n{'model':5s} | right | median tok | median waits | cap hits   (same {len(both)} questions, with pictures)")
    for name, R in (("4B", r4), ("8B", r8)):
        x = [R[i] for i in both]
        print(f"{name:5s} | {sum(r['right'] for r in x):2d}/{len(x):2d} | {st.median(r['total_tokens'] for r in x):>10,.0f} "
              f"| {st.median(r['waits'] for r in x):>12.0f} | {sum(not r['finished'] for r in x)}")
    print("\nPER QUESTION")
    for i in both:
        print(f"  {i:8s} gold {r8[i]['gold']} | 4B: {r4[i]['pred'] or '?'} {r4[i]['total_tokens']:>5} tok | 8B: {r8[i]['pred'] or '?'} {r8[i]['total_tokens']:>5} tok")
