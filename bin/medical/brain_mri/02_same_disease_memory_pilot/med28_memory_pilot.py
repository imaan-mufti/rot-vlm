# med28 - same-disease memory pilot (GPU, ~1.5-2 h, resumes if stopped)
# 4 target patients x 5 conditions x 3 seeds = 60 runs
# conditions: none / same / masked / other_family / placebo
# settings shared with Atique: temperature 0.6, top-p 0.95, max 8,192 new tokens, <=12k image tokens per case
import json, os, re, time, statistics, torch
from collections import defaultdict
from PIL import Image
from huggingface_hub import hf_hub_download
from datasets import load_dataset

BASE = "/content/drive/MyDrive/rot_med/brain_mri"
MEM  = json.load(open(os.path.join(BASE, "pilot_memories.json")))
OUT  = os.path.join(BASE, "memory_pilot_qwen4b.jsonl")
SEEDS = [0, 1, 2]
CONDS = ["none", "same", "masked", "other_family", "placebo"]
MAX_NEW, IMG_TOKEN_BUDGET = 8192, 12000

# ---------- model (reuses model4 if it is already loaded) ----------
MID = "Qwen/Qwen3-VL-4B-Thinking"
if "model4" not in globals():
    from transformers import Qwen3VLForConditionalGeneration
    model4 = Qwen3VLForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.float16, device_map="auto")
from transformers import AutoProcessor
proc = AutoProcessor.from_pretrained(MID)
model4.eval()

# ---------- the 4 target patients from the training split ----------
train = load_dataset("bio-nlp-umass/MedThinkVQA", split="train")
want = {f"Case number {t}" for t in MEM}
rows = {}
for i, title in enumerate(train["title"]):
    if title in want:
        rows[title.replace("Case number", "").strip()] = train[i]
assert len(rows) == len(MEM), f"found only {list(rows)}"

IMG_COLS = sorted({c.rsplit("_", 1)[0] if c.count("_") > 1 else c
                   for c in train.column_names if re.fullmatch(r"image_\d+", c)})
def get_images(r):
    imgs = []
    for col in IMG_COLS:
        if r.get(col) is not None:
            imgs.append(r[col].convert("RGB"))
        elif r.get(f"{col}_path"):
            p = hf_hub_download("bio-nlp-umass/MedThinkVQA", r[f"{col}_path"], repo_type="dataset")
            imgs.append(Image.open(p).convert("RGB"))
    return imgs

def shrink(imgs):
    # Qwen3-VL: about 1 image token per 32x32 pixels. Keep the whole case under the budget.
    per_img = IMG_TOKEN_BUDGET * 32 * 32 / max(1, len(imgs))
    out = []
    for im in imgs:
        w, h = im.size
        if w * h > per_img:
            s = (per_img / (w * h)) ** 0.5
            im = im.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)
        out.append(im)
    return out

def opts_text(o):
    if isinstance(o, str):
        try: o = json.loads(o)
        except Exception: return o
    if isinstance(o, dict):
        return "\n".join(f"{k}. {v}" for k, v in o.items())
    return "\n".join(f"{chr(65+i)}. {v}" for i, v in enumerate(o))

def build_prompt(r, n):
    return (f"These {n} images are from one patient's radiology case.\n\n"
            f"Clinical history: {r['CLINICAL_HISTORY']}\n\n"
            f"Which is the most likely diagnosis?\n{opts_text(r['options'])}\n\n"
            "Think it through, then end with one line: 'Final answer: <letter>'")

# the memory goes at the start of the model's own thinking, inside <think>
LEAD   = "Before looking at this patient, here is what I learned from earlier cases I got right:\n"
BRIDGE = "\n\nThese are general facts, not findings from this patient's images. Now for this patient. First,"
def hint_for(tgt, cond):
    if cond == "none":
        return ""
    return LEAD + MEM[tgt][cond] + BRIDGE

FINAL = re.compile(r"final answer\s*[:：]?\s*\**\s*[<\(\[]?\s*([A-E])\s*[\)\]>]?\s*(?:[.\s*]|$)", re.I)
WAIT  = re.compile(r"\b(?:wait|hmm|hold on|let me (?:re)?check|let's double[- ]check)\b", re.I)

def run_one(r, tgt, cond, seed):
    imgs = shrink(get_images(r))
    content = []
    for k, im in enumerate(imgs, 1):
        content += [{"type": "text", "text": f"Image {k}:"}, {"type": "image", "image": im}]
    content.append({"type": "text", "text": build_prompt(r, len(imgs))})
    text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    hint = hint_for(tgt, cond)
    if hint:
        text = text + hint if text.rstrip().endswith("<think>") else text + "<think>\n" + hint
    inputs = proc(text=[text], images=imgs, return_tensors="pt").to(model4.device)
    torch.manual_seed(seed)
    t0 = time.time()
    with torch.no_grad():
        out = model4.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.6, top_p=0.95)
    new = out[0, inputs["input_ids"].shape[1]:]
    gen = proc.decode(new, skip_special_tokens=True)
    thinking, _, answer = gen.partition("</think>")
    if not answer:
        answer = thinking[-400:]
    m = FINAL.findall(answer) or FINAL.findall(gen)
    pred = m[-1].upper() if m else "?"
    gold = str(r["correct_answer"]).strip().upper()[:1]
    return dict(target=tgt, family=MEM[tgt]["family"], condition=cond, seed=seed, memory=MEM[tgt].get(cond, "") if cond != "none" else "",
                gold=gold, pred=pred, right=pred == gold, tokens=int(len(new)), finished=len(new) < MAX_NEW,
                waits=len(WAIT.findall(thinking)), seconds=round(time.time() - t0, 1), thinking=thinking, answer=answer)

# ---------- run (skips runs already saved, so you can restart safely) ----------
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        if l.strip():
            d = json.loads(l); done.add((d["target"], d["condition"], d["seed"]))
todo = [(t, c, s) for s in SEEDS for t in MEM for c in CONDS if (t, c, s) not in done]
print(f"{len(done)} runs already saved, {len(todo)} to go")
for i, (t, c, s) in enumerate(todo, 1):
    rec = run_one(rows[t], t, c, s)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{i}/{len(todo)}] {t} {c:12s} seed {s}: pred {rec['pred']} gold {rec['gold']} "
          f"{'RIGHT' if rec['right'] else 'wrong'}  {rec['tokens']} tok  {rec['waits']} waits  {rec['seconds']}s")

# ---------- summary table ----------
res = defaultdict(list)
for l in open(OUT):
    if l.strip():
        d = json.loads(l); res[(d["target"], d["condition"])].append(d)
print("\n" + f"{'target':8s} " + " ".join(f"{c:>16s}" for c in CONDS))
for t in MEM:
    cells = []
    for c in CONDS:
        rs = res[(t, c)]
        cells.append(f"{sum(x['right'] for x in rs)}/{len(rs)} {int(statistics.median([x['tokens'] for x in rs])) if rs else 0:>5d}tok")
    print(f"{t:8s} " + " ".join(f"{x:>16s}" for x in cells))
print("\n(each cell = runs right / runs done, median thinking tokens)")
