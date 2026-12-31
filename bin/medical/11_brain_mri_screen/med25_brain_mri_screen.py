# MED STEP 25 (Qwen3-VL-4B-Thinking, L4): screen 25 random BRAIN MRI patients (train split, MRI only, <= 8 images).
# Measures thinking length, loops and accuracy. RUN=False: CPU preview. RUN=True: ~25 runs, ~45-60 min.
# Train pictures are often NOT inside the table (image_XX is None); then the file named in image_XX_path is downloaded.
import os, re, json, time, random, statistics as st, collections, torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
RUN, N, SEED, CAP = True, 25, 0, 8192
from google.colab import drive; drive.mount("/content/drive")
D = "/content/drive/MyDrive/rot_med/brain_mri"; os.makedirs(D, exist_ok=True); OUT = f"{D}/screen_qwen4b.jsonl"
def load(f): return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
BRAIN = r"\b(?:brain|cerebr\w*|cerebell\w*|intracran\w*|white matter|frontal lobe|temporal lobe|parietal|occipital|basal ganglia|thalam\w*|corpus callosum)\b"
REG = {"brain": BRAIN, "heart": r"\b(?:heart|cardiac|myocard\w*|pericard\w*|atri(?:um|al)|ventricle\w*)\b",
       "spine": r"\b(?:spine|spinal|vertebra\w*|disc)\b", "knee/joint": r"\b(?:knee|shoulder|hip|ankle|wrist|elbow|joint)\b",
       "liver": r"\b(?:liver|hepat\w*)\b"}
ds = load_dataset("bio-nlp-umass/MedThinkVQA", split="train")
IMG_COLS = sorted(c for c in ds.column_names if re.fullmatch(r"image_\d+", c))      # image_01, image_02, ...
meta = ds.remove_columns(IMG_COLS)
mods = [c for c in meta.column_names if c.endswith("_modality") and not c.endswith("sub_modality")]
caps = [c for c in meta.column_names if c.endswith("_caption")]
pool = []
for i, r in enumerate(meta):
    if {str(r[c]).strip() for c in mods if r[c]} != {"MRI"} or int(r["image_count"]) > 8: continue
    text = (str(r["IMAGING_FINDINGS"]) + " " + " ".join(str(r[c]) for c in caps if r[c])).lower()
    hits = {k: len(re.findall(p, text)) for k, p in REG.items()}
    if max(hits, key=hits.get) == "brain" and hits["brain"] >= 2: pool.append(i)
random.Random(11).shuffle(pool); pick = pool[:N]
print(f"brain-MRI patients with <= 8 images in train: {len(pool)} | screening {len(pick)}")
print("images per patient:", collections.Counter(int(meta[i]["image_count"]) for i in pick))
for i in pick[:3]:
    r = meta[i]; print(f"\n[{r['title']}] answer {r['correct_answer']} - {r['correct_answer_text']}\n  history: {str(r['CLINICAL_HISTORY'])[:200]}\n  options: {r['options']}")

def get_images(r):
    """Every picture of one patient, in order: from the table if stored there, otherwise downloaded from image_XX_path."""
    imgs = []
    for col in IMG_COLS:
        if r[col] is not None:
            imgs.append(r[col].convert("RGB"))
        elif r.get(f"{col}_path"):
            p = hf_hub_download("bio-nlp-umass/MedThinkVQA", r[f"{col}_path"], repo_type="dataset")
            imgs.append(Image.open(p).convert("RGB"))
    return imgs
def opt_text(o):
    if isinstance(o, dict): return "\n".join(f"{k}. {v}" for k, v in o.items())
    if isinstance(o, list): return "\n".join(f"{chr(65+j)}. {v}" for j, v in enumerate(o))
    return str(o)
def letter(t):
    m = re.findall(r"final answer\s*[:：]?\s*\**\s*[<\(\[]?\s*([A-E])\s*[\)\]>]?\s*(?:[.\s*]|$)", t, flags=re.I); return m[-1].upper() if m else ""
WAIT = re.compile(r"\b(?:wait|hmm|hold on|let me (?:re)?check|let's double[- ]check)\b", re.I)

if RUN:
    from transformers import AutoProcessor
    try: from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError: from transformers import AutoModelForMultimodalLM as AutoVLM
    if "model4" not in globals():
        processor4 = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Thinking")
        model4 = AutoVLM.from_pretrained("Qwen/Qwen3-VL-4B-Thinking", dtype=torch.float16, device_map="auto").eval()
    done = {x["title"] for x in load(OUT)}
    for i in pick:
        r = ds[i]
        if r["title"] in done: continue
        imgs = get_images(r)
        if not imgs: print(f"{r['title']}: no images found, skipped"); continue
        content = []
        for k in range(len(imgs)): content += [{"type": "text", "text": f"Image {k + 1}:"}, {"type": "image"}]
        content.append({"type": "text", "text": f"These {len(imgs)} images are from one patient's radiology case.\nClinical history: {r['CLINICAL_HISTORY']}\n\n"
                        f"Question: What is the most likely diagnosis?\nOptions:\n{opt_text(r['options'])}\n\nEnd with one line: 'Final answer: <letter>'."})
        text = processor4.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        inputs = processor4(text=[text], images=imgs, return_tensors="pt").to(model4.device)
        torch.manual_seed(SEED); t0 = time.time()
        with torch.no_grad(): out = model4.generate(**inputs, max_new_tokens=CAP, do_sample=True)
        g = out[0][inputs["input_ids"].shape[-1]:]; dec = processor4.decode(g, skip_special_tokens=False)
        for t in ["<|im_end|>", "<|endoftext|>", "<think>"]: dec = dec.replace(t, "")
        th, ans = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
        pred = letter(ans) or letter(th[-400:])
        rec = {"title": r["title"], "row": i, "n_images": len(imgs), "gold": r["correct_answer"], "answer_text": r["correct_answer_text"],
               "pred": pred, "right": pred == r["correct_answer"], "total_tokens": int(g.shape[0]), "finished": bool(g.shape[0] < CAP),
               "waits": len(WAIT.findall(th)), "seconds": round(time.time() - t0, 1), "thinking": th.strip(), "answer": ans.strip()}
        with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")
        print(f"{r['title']:18s} | {len(imgs)} img | {rec['total_tokens']:>5} tok | waits {rec['waits']:>3} | pred {pred or '?'} gold {rec['gold']} "
              f"{'right' if rec['right'] else 'WRONG'}{'' if rec['finished'] else ' | CAP HIT'}")
        del inputs, out; torch.cuda.empty_cache()
    rs = load(OUT); T = [r["total_tokens"] for r in rs]
    print(f"\nBRAIN MRI SCREEN: right {sum(r['right'] for r in rs)}/{len(rs)} | median {st.median(T):,.0f} tok | >=2500: {sum(t >= 2500 for t in T)}/{len(rs)} "
          f"| median waits {st.median(r['waits'] for r in rs):.0f} | cap hits {sum(not r['finished'] for r in rs)}")
    print("\nPER PATIENT (sorted by tokens)")
    for r in sorted(rs, key=lambda r: -r["total_tokens"]):
        print(f"  {r['title']:18s} | {r['n_images']} img | {r['total_tokens']:>5} tok | waits {r['waits']:>3} | {'right' if r['right'] else 'WRONG'} | {r['answer_text'][:60]}")
