# MED STEP 31 (supervisor task 2, by 5 Jan): Qwen3-VL-8B-Thinking, NO memory, on 50 FullView TRAINING patients
# from different body areas. Goal set by the supervisor: at least 17 of 50 right (34%). Used to choose the model.
#
# Rules, written BEFORE any answer:
#   Cases   : 50 still-public training patients of MedThinkVQA-FullView (Dec 2026 release), spread over body areas
#             (area from the radiologist's findings; taken in turn from each area, random order with seed 31).
#             The 4 experiment-12 patients are left out.
#   Model   : Qwen/Qwen3-VL-8B-Thinking, bf16, temperature 0.6, top-p 0.95, seed 0, max 8,192 new tokens.
#   Prompt  : the same as experiment 12 / med28 ("Image k:" labels, history, options, "Final answer: <letter>").
#   Images  : all images of the case, <= 12,000 image tokens per case.
#   Scoring : no letter, or cut off at the limit, counts as wrong.
#
# STEP = "pick"   (CPU, ~5 min): chooses the 50 patients and saves the list.
# STEP = "run"    (GPU, A100 recommended: 8B is tight on an L4; ~2-3 h, resumable).
# STEP = "report" (CPU): right of 50 (target 17), tokens, limit hits, and per body area.
import os, re, json, time, random, statistics, collections
STEP = "pick"
N, TARGET, MAX_NEW, IMG_TOKEN_BUDGET, TEMP, TOP_P = 50, 17, 8192, 12000, 0.6, 0.95
REPO, MID = "bio-nlp-umass/MedThinkVQA-FullView", "Qwen/Qwen3-VL-8B-Thinking"
SKIP = {"17237", "19318", "14484", "6816"}
from google.colab import drive; drive.mount("/content/drive")
D = "/content/drive/MyDrive/rot_med/model_choice"; os.makedirs(D, exist_ok=True)
LIST, OUT = f"{D}/cases_50_mixed.json", f"{D}/answers_qwen8b.jsonl"
def load(f): return [json.loads(l) for l in open(f) if l.strip()] if os.path.exists(f) else []

AREAS = [  # first match wins, so the more specific areas come first
    ("breast", r"\bbreast|mammo"),
    ("heart/vessels", r"\b(heart|cardiac|myocard|pericard|aort|coronary|ventricl\w* (wall|function))"),
    ("brain/head", r"\b(brain|cerebr|cerebell|intracran|white matter|ventricles|orbit|sinus|skull)"),
    ("neck", r"\b(thyroid|parotid|larynx|pharyn|neck)"),
    ("spine", r"\b(spine|spinal|vertebra|disc|cord)"),
    ("chest/lung", r"\b(lung|pulmonary|pleura|mediastin|bronch|thorax|chest)"),
    ("abdomen", r"\b(liver|hepat|pancrea|spleen|kidney|renal|bowel|colon|stomach|gastr|biliary|gallbladder|adrenal|abdomen)"),
    ("pelvis/genital", r"\b(uter|ovar|prostat|bladder|testi|scrot|pelvi|rectum|placenta)"),
    ("bone/joint", r"\b(bone|femur|tibia|humer|knee|shoulder|hip|ankle|wrist|elbow|joint|fractur|muscle|tendon)"),
]
def area(text):
    t = text.lower()
    return next((a for a, p in AREAS if re.search(p, t)), "other")

if STEP == "pick" or not os.path.exists(LIST):
    from datasets import load_dataset
    ds = load_dataset(REPO, split="train")
    meta = ds.remove_columns([c for c in ds.column_names if re.fullmatch(r"image_\d+", c)])
    by = collections.defaultdict(list)
    for r in meta:
        cid = str(r["title"]).split()[-1]
        paths = [r[c] for c in r if re.fullmatch(r"image_\d+_path", c) and r[c]]
        if cid in SKIP or not str(r.get("CLINICAL_HISTORY") or "").strip() or not paths: continue
        by[area(str(r.get("IMAGING_FINDINGS") or ""))].append(cid)
    rnd = random.Random(31)
    for a in by: by[a].sort(key=int); rnd.shuffle(by[a])
    order = [a for a, _ in AREAS] + ["other"]; pick = []
    while len(pick) < N and any(by[a] for a in order):
        for a in order:
            if by[a] and len(pick) < N: pick.append({"id": by[a].pop(), "area": a})
    json.dump(pick, open(LIST, "w"))
    print("training patients per area (still public):", {a: len(by[a]) for a in order})
    print(f"picked {len(pick)}:", dict(collections.Counter(p["area"] for p in pick)))
    print("saved ->", LIST)

if STEP == "run":
    import torch
    from PIL import Image
    from datasets import load_dataset
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if "model8" not in globals():
        model8 = Qwen3VLForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map="auto")
    proc = AutoProcessor.from_pretrained(MID); model8.eval()
    C = json.load(open(LIST)); want = {c["id"]: c["area"] for c in C}
    ds = load_dataset(REPO, split="train")
    idx = {str(t).split()[-1]: i for i, t in enumerate(ds["title"]) if str(t).split()[-1] in want}
    def images(r):
        cols = sorted((c for c in r if re.fullmatch(r"image_\d+", c)), key=lambda c: int(c.split("_")[1]))
        ims = []
        for c in cols:
            v = r[c]
            if v is None: continue
            if isinstance(v, dict):
                import io; v = Image.open(io.BytesIO(v["bytes"])) if v.get("bytes") else Image.open(v["path"])
            ims.append(v.convert("RGB"))
        per = IMG_TOKEN_BUDGET * 32 * 32 / max(1, len(ims)); out = []
        for im in ims:
            w, h = im.size
            if w * h > per:
                s = (per / (w * h)) ** 0.5; im = im.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)
            out.append(im)
        return out
    def opts_text(o):
        o = json.loads(o) if isinstance(o, str) else o
        return "\n".join(f"{k}. {v}" for k, v in o.items()) if isinstance(o, dict) else "\n".join(f"{chr(65+i)}. {v}" for i, v in enumerate(o))
    FINAL = re.compile(r"final answer\s*[:：]?\s*\**\s*[<\(\[]?\s*([A-E])\s*[\)\]>]?\s*(?:[.\s*]|$)", re.I)
    done = {d["id"] for d in load(OUT)}
    todo = [c for c in C if c["id"] not in done]
    print(f"{len(C)} cases | {len(done)} saved | {len(todo)} to go")
    for n, c in enumerate(todo, 1):
        r = ds[idx[c["id"]]]; ims = images(r)
        content = []
        for k, im in enumerate(ims, 1): content += [{"type": "text", "text": f"Image {k}:"}, {"type": "image", "image": im}]
        content.append({"type": "text", "text": f"These {len(ims)} images are from one patient's radiology case.\n\n"
                        f"Clinical history: {r['CLINICAL_HISTORY']}\n\nWhich is the most likely diagnosis?\n{opts_text(r['options'])}\n\n"
                        "Think it through, then end with one line: 'Final answer: <letter>'"})
        x = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[x], images=ims, return_tensors="pt").to(model8.device)
        torch.manual_seed(0); t0 = time.time()
        with torch.no_grad():
            y = model8.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP, top_p=TOP_P)[0, inputs["input_ids"].shape[1]:]
        gen = proc.decode(y, skip_special_tokens=True); thinking, _, answer = gen.partition("</think>")
        full = len(y) >= MAX_NEW
        m = [] if full else (FINAL.findall(answer) or FINAL.findall(gen))
        pred = m[-1].upper() if m else "?"; gold = str(r["correct_answer"]).strip().upper()[:1]
        rec = dict(id=c["id"], area=c["area"], gold=gold, pred=pred, right=pred == gold, tokens=int(len(y)),
                   prompt_tokens=int(inputs["input_ids"].shape[1]), finished=not full, n_images=len(ims),
                   seconds=round(time.time() - t0, 1), thinking=thinking, answer=answer)
        with open(OUT, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(todo)}] {c['id']:>6} {c['area']:15s} {pred} (right {gold}) {rec['tokens']:>5} tok{' LIMIT' if full else ''} {rec['seconds']}s")
    print("RUN DONE - set STEP = 'report'")

if STEP in ("run", "report"):
    R = load(OUT)
    if R:
        k = sum(r["right"] for r in R)
        print(f"\nQwen3-VL-8B-Thinking, no memory, FullView Dec 2026 train: {k}/{len(R)} right ({100*k/len(R):.1f}%) | target {TARGET}/{N}")
        print(f"median generated tokens {int(statistics.median(r['tokens'] for r in R))}, median prompt tokens {int(statistics.median(r['prompt_tokens'] for r in R))}, "
              f"token-limit runs {sum(not r['finished'] for r in R)}, median {statistics.median(r['seconds'] for r in R):.0f} s per question")
        print("MEETS THE TARGET" if len(R) == N and k >= TARGET else "below the target" if len(R) == N else "(not finished yet)")
        print("\nper body area (descriptive only):")
        for a, rs in sorted(collections.defaultdict(list, {a: [r for r in R if r['area'] == a] for a in {r['area'] for r in R}}).items()):
            print(f"  {a:15s} {sum(r['right'] for r in rs)}/{len(rs)}")
