# MED STEP 23 (Qwen3-VL-4B-Thinking, Colab L4): MedXpertQA MM screen with CORRECT figure labels.
# WHY: the first screen labelled pictures "Image 1..k" while the questions say "Figure A..F", which confused the model.
# WHAT: 30 questions (the 15 from the first screen + 15 new), each run twice: WITH the pictures (labelled "Figure A:" ...)
#       and WITHOUT them (text only), 1 seed. Tells us: real thinking length, accuracy, and whether the pictures matter.
# RUN=False: CPU preview (prints 2 prompts + picture labels). RUN=True: ~60 runs, roughly 2 h and ~4 units on an L4.
# Resumable: every run is appended to Drive; finished runs are skipped.
import os, re, json, time, random, zipfile, statistics as st
RUN = False
SEED, CAP = 0, 8192
from google.colab import drive; drive.mount("/content/drive")
D = "/content/drive/MyDrive/rot_med/medxpert"; os.makedirs(D, exist_ok=True)
OUT = f"{D}/screen_labels_qwen4b.jsonl"
OLD = "/content/drive/MyDrive/rot_med/dataset_screen_medical/screen_medical_qwen4b.jsonl"
IMG_DIR = "/content/medxpertqa_images"
def load(f): return [json.loads(l) for l in open(f)] if os.path.exists(f) else []

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
ds = load_dataset("TsinghuaC3I/MedXpertQA", name="MM", split="test")
by_id = {r["id"]: r for r in ds}
FIRST15 = ["MM-795", "MM-1468", "MM-478", "MM-807", "MM-1505", "MM-1279", "MM-1143", "MM-1432", "MM-83", "MM-1956",
           "MM-1581", "MM-1326", "MM-1023", "MM-896", "MM-770"]
rest = [i for i in by_id if i not in FIRST15]; random.Random(7).shuffle(rest)
IDS = FIRST15 + rest[:15]

# extract only the pictures we need from images.zip
need = {os.path.basename(f) for i in IDS for f in by_id[i]["images"]}
have = {f for _, _, fs in os.walk(IMG_DIR) for f in fs}
if need - have:
    zp = hf_hub_download("TsinghuaC3I/MedXpertQA", "images.zip", repo_type="dataset")
    with zipfile.ZipFile(zp) as z:
        for m in z.namelist():
            if os.path.basename(m) in need: z.extract(m, IMG_DIR)
paths = {f: os.path.join(r, f) for r, _, fs in os.walk(IMG_DIR) for f in fs}

def fig_label(fname, k):
    m = re.search(r"-([a-z])\.\w+$", fname, re.I)          # MM-807-a.jpeg -> "Figure A"
    return f"Figure {m.group(1).upper()}" if m else f"Figure {chr(65 + k)}"
def prompt_text(r, with_images):
    q = r["question"].strip()
    if not with_images:
        q += "\n\n(The figures are not available. Answer from the text alone.)"
    return q + "\n\nEnd with one line: 'Final answer: <letter>'."
def letter(t):   # strict: a single letter A-E right after "Final answer:", not the first letter of a word
    m = re.findall(r"final answer\s*[:：]?\s*\**\s*[<\(\[]?\s*([A-E])\s*[\)\]>]?\s*(?:[.\s*]|$)", t, flags=re.I)
    return m[-1].upper() if m else ""
WAIT = re.compile(r"\b(?:wait|hmm|hold on|let me (?:re)?check|let's double[- ]check)\b", re.I)

for i in IDS[:2]:
    r = by_id[i]
    print(f"\n===== {i} | gold {r['label']} | {r['medical_task']} / {r['body_system']} / {r['question_type']}")
    print("pictures:", [(fig_label(f, k), f, f in paths) for k, f in enumerate(r["images"])])
    print(prompt_text(r, True)[:700])
print(f"\n{len(IDS)} questions | pictures found: {sum(f in paths for i in IDS for f in by_id[i]['images'])}/{sum(len(by_id[i]['images']) for i in IDS)}")

if RUN:
    import torch
    from transformers import AutoProcessor
    try: from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError: from transformers import AutoModelForMultimodalLM as AutoVLM
    if "model4" not in globals():
        processor4 = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Thinking")
        model4 = AutoVLM.from_pretrained("Qwen/Qwen3-VL-4B-Thinking", dtype=torch.float16, device_map="auto").eval()
    def gen(r, with_images):
        torch.manual_seed(SEED); content, imgs = [], []
        if with_images:
            for k, f in enumerate(r["images"]):
                content += [{"type": "text", "text": fig_label(f, k) + ":"}, {"type": "image"}]
                imgs.append(Image.open(paths[f]).convert("RGB"))
        content.append({"type": "text", "text": prompt_text(r, with_images)})
        text = processor4.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        inputs = processor4(text=[text], images=imgs or None, return_tensors="pt").to(model4.device)
        t0 = time.time()
        with torch.no_grad(): out = model4.generate(**inputs, max_new_tokens=CAP, do_sample=True)
        g = out[0][inputs["input_ids"].shape[-1]:]; dec = processor4.decode(g, skip_special_tokens=False)
        for t in ["<|im_end|>", "<|endoftext|>", "<think>"]: dec = dec.replace(t, "")
        th, ans = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
        return {"total_tokens": int(g.shape[0]), "finished": bool(g.shape[0] < CAP), "seconds": round(time.time() - t0, 1),
                "thinking": th.strip(), "answer": ans.strip()}
    done = {(x["id"], x["with_images"]) for x in load(OUT)}
    for i in IDS:
        r = by_id[i]
        for with_images in (True, False):
            if (i, with_images) in done: continue
            res = gen(r, with_images); pred = letter(res["answer"]) or letter(res["thinking"][-400:])
            rec = {"id": i, "with_images": with_images, "seed": SEED, "n_images": len(r["images"]), "gold": r["label"], "pred": pred,
                   "right": pred == r["label"], "waits": len(WAIT.findall(res["thinking"])), "medical_task": r["medical_task"],
                   "body_system": r["body_system"], "question_type": r["question_type"], **res}
            with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")
            print(f"{i:8s} images={with_images!s:5} | {res['total_tokens']:>5} tok | waits {rec['waits']:>3} | pred {pred or '?'} gold {r['label']} "
                  f"{'right' if rec['right'] else 'WRONG'}{'' if res['finished'] else ' | CAP HIT'}")

    rs = load(OUT)
    print(f"\n{'condition':14s} | right | median tok | >=2500 tok | median waits | cap hits")
    for w in (True, False):
        x = [r for r in rs if r["with_images"] == w]
        if x: print(f"{'with pictures' if w else 'text only':14s} | {sum(r['right'] for r in x):2d}/{len(x):2d} | {st.median(r['total_tokens'] for r in x):>10,.0f} "
                    f"| {sum(r['total_tokens'] >= 2500 for r in x):>4d}/{len(x):<4d} | {st.median(r['waits'] for r in x):>11.0f} | {sum(not r['finished'] for r in x)}")
    old = {r["id"]: r for r in load(OLD) if r["dataset"] == "medxpertqa_mm"}
    print("\nPER QUESTION (sorted by tokens with pictures) | old = first screen with 'Image k' labels")
    for i in sorted(IDS, key=lambda i: -next((r["total_tokens"] for r in rs if r["id"] == i and r["with_images"]), 0)):
        a = {r["with_images"]: r for r in rs if r["id"] == i}
        if True not in a: continue
        o = old.get(i)
        print(f"  {i:8s} gold {a[True]['gold']} | pictures: {a[True]['pred'] or '?'} {a[True]['total_tokens']:>5} tok w{a[True]['waits']:<3} "
              f"| text only: {(a.get(False) or {}).get('pred', '-') or '?'} {(a.get(False) or {}).get('total_tokens', 0):>5} tok "
              f"| old: {o['pred'] + ' ' + str(o['total_tokens']) + ' tok' if o else '-'}")
