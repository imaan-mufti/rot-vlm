# med28b - pack the memory pilot into ONE file for the trace page (CPU, ~1 min)
# Output: /content/drive/MyDrive/rot_med/brain_mri/pilot_bundle.json  -> download it and upload it in the chat
import json, os, io, re, base64
from PIL import Image
from huggingface_hub import hf_hub_download
from datasets import load_dataset

BASE = "/content/drive/MyDrive/rot_med/brain_mri"
MEM  = json.load(open(os.path.join(BASE, "pilot_memories.json")))
RUNS = [json.loads(l) for l in open(os.path.join(BASE, "memory_pilot_qwen4b.jsonl")) if l.strip()]
SCREEN = [json.loads(l) for l in open(os.path.join(BASE, "toxmet_screen_qwen4b.jsonl")) if l.strip()]

# the 4 target patients (reuses `rows` from med28 if it is still in memory)
if "rows" not in globals() or set(rows) != set(MEM):
    train = load_dataset("bio-nlp-umass/MedThinkVQA", split="train")
    want = {f"Case number {t}" for t in MEM}
    rows = {t.replace("Case number", "").strip(): train[i] for i, t in enumerate(train["title"]) if t in want}

def small_b64(im, side=480):
    im = im.convert("RGB"); im.thumbnail((side, side))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()

def images_of(r):
    out = []
    for k in range(1, 30):
        col = f"image_{k:02d}"
        if col not in r: break
        im = r.get(col)
        if im is None and r.get(f"{col}_path"):
            im = Image.open(hf_hub_download("bio-nlp-umass/MedThinkVQA", r[f"{col}_path"], repo_type="dataset"))
        if im is None: continue
        out.append(dict(b64=small_b64(im), caption=r.get(f"{col}_caption") or "",
                        modality=r.get(f"{col}_modality") or "", sub=r.get(f"{col}_sub_modality") or ""))
    return out

patients = {}
for t, r in rows.items():
    patients[t] = dict(
        title=r["title"], history=r["CLINICAL_HISTORY"], findings=r["IMAGING_FINDINGS"],
        options=r["options"], gold=str(r["correct_answer"]).strip().upper()[:1], gold_text=r["correct_answer_text"],
        images=images_of(r),
        screen=[dict(seed=s.get("seed"), pred=s.get("pred"), right=s.get("right"), tokens=s.get("total_tokens"), waits=s.get("waits"))
                for s in SCREEN if str(s.get("title", "")).replace("Case number", "").strip() == t])
    print(t, r["correct_answer_text"], "|", len(patients[t]["images"]), "images")

bundle = dict(memories=MEM, runs=RUNS, patients=patients)
OUT = os.path.join(BASE, "pilot_bundle.json")
json.dump(bundle, open(OUT, "w"), ensure_ascii=False)
print(f"\n{len(RUNS)} runs saved -> {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)")
