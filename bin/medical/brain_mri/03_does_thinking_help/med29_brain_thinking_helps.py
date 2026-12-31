# MED STEP 29 (Qwen3-VL-4B-Thinking, Colab L4): does THINKING help on BRAIN scans (MRI and CT)?
# Copies Atique's test 013 (lung, PatternDistill) on brain MRI, so lung and brain can be compared.
#
# Rules, written BEFORE any answer (do not change after the run starts):
#   Cases   : up to 450 brain cases from MedThinkVQA-FullView that are still public, imaged with MRI and/or CT only.
#             Order: MRI-only cases first (test, then shuffled train), then CT and CT+MRI cases (same order).
#             Same list for every version. The main test uses all cases; MRI and CT are only described apart.
#   Model   : Qwen/Qwen3-VL-4B-Thinking, temperature 0.6, top-p 0.95, one answer per case and version.
#   Images  : all images of the case, no labels, each <= 1,024 image tokens and <= 12,000 per case (as in 013).
#   Versions (same prompt; only the ending and the thinking switch change):
#     letter   : thinking closed, "Answer:" pre-written, only the letter          (max 5 new tokens)
#     short    : thinking closed, two short steps, then "Answer: <letter>"        (max 1,000)
#     thinking : thinking open, same two steps, then "Answer: <letter>"          (max 8,192)
#   No letter, or cut off at the limit, counts as wrong.
#   THINKING HELPS on brain scans only if thinking is >= 5 points above BOTH short and letter,
#   each with exact McNemar p < 0.05 (Holm over the 2 tests). Otherwise: "not shown".
#
# STEP = "inspect" (CPU, ~5 min): prints FullView's columns, counts brain cases (MRI / CT / both), saves the case list.
# STEP = "run"     (GPU, resumable): ~1 h for letter+short, thinking ~60-80 s per case on an L4 (~8-10 h for 450).
#                   Every answer is saved to Drive at once; just run the cell again after a disconnect.
# STEP = "report"  (CPU): accuracy, tokens, cut-offs and the two tests.
import os, re, json, time, random, collections
from math import comb
STEP = "inspect"
N_MAX, CAP = 450, {"letter": 5, "short": 1000, "thinking": 8192}
REPO = "bio-nlp-umass/MedThinkVQA-FullView"
TEMP, TOP_P = 0.6, 0.95
from google.colab import drive; drive.mount("/content/drive")
D = "/content/drive/MyDrive/rot_med/brain_thinking"; os.makedirs(D, exist_ok=True)
LIST, OUT = f"{D}/cases_brain_mri_ct.json", f"{D}/answers_qwen4b.jsonl"
def load(f): return [json.loads(l) for l in open(f)] if os.path.exists(f) else []

BRAIN = r"\b(?:brain|cerebr\w*|cerebell\w*|intracran\w*|white matter|frontal lobe|temporal lobe|parietal|occipital|basal ganglia|thalam\w*|corpus callosum)\b"
REG = {"brain": BRAIN, "heart": r"\b(?:heart|cardiac|myocard\w*|pericard\w*|atri(?:um|al)|ventricle\w*)\b",
       "spine": r"\b(?:spine|spinal|vertebra\w*|disc)\b", "knee/joint": r"\b(?:knee|shoulder|hip|ankle|wrist|elbow|joint)\b",
       "liver": r"\b(?:liver|hepat\w*)\b"}

def image_paths(r):
    """Image file paths of one case, in order (FullView stores them in image_XX_path)."""
    cols = sorted(c for c in r if re.fullmatch(r"image_\d+_path", c))
    return [r[c] for c in cols if r[c]]

def cases():
    if os.path.exists(LIST): return json.load(open(LIST))
    from datasets import load_dataset, get_dataset_split_names
    splits = get_dataset_split_names(REPO); print("splits:", splits)
    G = {"MRI": [], "CT": []}
    for split in [s for s in ("test", "train") if s in splits]:
        ds = load_dataset(REPO, split=split)
        img = [c for c in ds.column_names if re.fullmatch(r"image_\d+", c)]
        meta = ds.remove_columns(img) if img else ds
        print(f"\n{split}: {len(meta)} rows | columns: {meta.column_names[:12]} ... ({len(meta.column_names)} in all)")
        mods = [c for c in meta.column_names if c.endswith("_modality") and not c.endswith("sub_modality")]
        caps = [c for c in meta.column_names if c.endswith("_caption")]
        P = {"MRI": [], "CT": []}
        for r in meta:
            if not str(r.get("CLINICAL_HISTORY") or "").strip() or not image_paths(r): continue      # withdrawn or empty case
            mset = {str(r[c]).strip() for c in mods if r[c]}
            if not mset or not mset <= {"MRI", "CT"}: continue
            group = "MRI" if mset == {"MRI"} else "CT" if mset == {"CT"} else "CT+MRI"
            text = (str(r.get("IMAGING_FINDINGS") or "") + " " + " ".join(str(r[c]) for c in caps if r[c])).lower()
            hits = {k: len(re.findall(p, text)) for k, p in REG.items()}
            if max(hits, key=hits.get) != "brain" or hits["brain"] < 2: continue
            o = r["options"]; o = json.loads(o) if isinstance(o, str) else o
            o = dict(o) if isinstance(o, dict) else {chr(65 + j): v for j, v in enumerate(o)}
            P["MRI" if group == "MRI" else "CT"].append({"id": str(r["title"]).split()[-1], "split": split, "group": group, "history": r["CLINICAL_HISTORY"], "choices": o,
                      "right": str(r["correct_answer"]).strip().upper()[:1], "answer_text": r.get("correct_answer_text"),
                      "paths": image_paths(r)})
        for g in P:
            P[g].sort(key=lambda c: c["id"])
            if split == "train": random.Random(29).shuffle(P[g])
            G[g] += P[g]
        print(f"{split}: {len(P['MRI'])} brain MRI-only cases, {len(P['CT'])} brain CT or CT+MRI cases still public")
    C = (G["MRI"] + G["CT"])[:N_MAX]; json.dump(C, open(LIST, "w"), ensure_ascii=False)
    print("groups:", dict(collections.Counter(c["group"] for c in C)))
    print(f"\nsaved {len(C)} cases -> {LIST} | test {sum(c['split'] == 'test' for c in C)}, train {sum(c['split'] == 'train' for c in C)}")
    print("images per case:", dict(sorted(collections.Counter(len(c["paths"]) for c in C).items())))
    print("answer letters:", dict(collections.Counter(c["right"] for c in C)))
    return C

def prompt(c, kind):
    ch = "\n".join(f"{L}. {t}" for L, t in c["choices"].items())
    end = ("Reply with one line only: Answer: <letter>" if kind == "letter" else
           "Work in these steps, with one or two short sentences for each:\n1. List what is abnormal in the scans.\n"
           "2. Check each choice against the scans and the history.\nThen end with one line: Answer: <letter>")
    return f"Given the clinical history and associated radiology images, select the most likely diagnosis from the options.\n{ch}\n\n{end}"

def letter(t):
    m = re.findall(r"(?i:answer)\W*([A-E])\b", t)
    if m: return m[-1].upper()
    last = t.strip().splitlines()[-1].strip() if t.strip() else ""
    return last[0].upper() if last[:1].upper() in "ABCDE" and (len(last) == 1 or not last[1:2].isalpha()) else None

if STEP == "inspect":
    C = cases()
    if C:
        c = C[0]; print(f"\nexample [{c['id']}] answer {c['right']} - {c['answer_text']}\n  history: {str(c['history'])[:200]}\n  images: {c['paths'][:3]}")
        print("\n--- short prompt ---\n" + prompt(c, "short"))

if STEP == "run":
    import torch
    from PIL import Image
    from huggingface_hub import hf_hub_download
    from transformers import AutoProcessor
    try: from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError: from transformers import AutoModelForMultimodalLM as AutoVLM
    MID = "Qwen/Qwen3-VL-4B-Thinking"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if "model4" not in globals():
        model4 = AutoVLM.from_pretrained(MID, dtype=dtype, device_map="auto").eval()
    proc = AutoProcessor.from_pretrained(MID); tok = proc.tokenizer

    import io
    from datasets import load_dataset
    DS = {sp: load_dataset(REPO, split=sp) for sp in ("test", "train")}            # already cached by the inspect step
    IDX = {sp: {str(t).split()[-1]: i for i, t in enumerate(DS[sp]["title"])} for sp in DS}
    def to_rgb(v):
        if v is None: return None
        if isinstance(v, dict): v = Image.open(io.BytesIO(v["bytes"])) if v.get("bytes") else Image.open(v["path"])
        return v.convert("RGB")
    def images(c):
        """FullView keeps the pictures inside the table (image_01, image_02, ...), in the same order as image_XX_path."""
        r = DS[c["split"]][IDX[c["split"]][c["id"]]]
        cols = sorted((k for k in r if re.fullmatch(r"image_\d+", k)), key=lambda k: int(k.split("_")[1]))
        ims = [im for im in (to_rgb(r[k]) for k in cols) if im is not None]
        if not ims:                                                                   # fallback: separate files
            ims = [Image.open(hf_hub_download(REPO, p, repo_type="dataset")).convert("RGB") for p in c["paths"]]
        per = min(1024, 12000 // max(1, len(ims))) * 32 * 32          # ~1 image token per 32x32 pixels
        out = []
        for im in ims:
            w, h = im.size
            if w * h > per:
                s = (per / (w * h)) ** 0.5; im = im.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)
            out.append(im)
        return out

    C = cases(); done = {(r["id"], r["kind"]) for r in load(OUT)}
    todo = [(c, k) for c in C for k in CAP if (c["id"], k) not in done]
    print(f"{len(C)} cases | {len(done)} answers saved | {len(todo)} to go"); t_all = time.time()
    for n, (c, kind) in enumerate(todo, 1):
        ims = images(c)
        content = [{"type": "text", "text": f"Clinical history: {c['history']}"}] + [{"type": "image"} for _ in ims] + [{"type": "text", "text": prompt(c, kind)}]
        x = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        opened = x.rstrip().endswith("<think>")
        if kind == "thinking": x += "" if opened else "<think>\n"
        else: x += ("</think>\n\n" if opened else "<think>\n</think>\n\n") + ("Answer:" if kind == "letter" else "")
        inputs = proc(text=[x], images=ims, return_tensors="pt").to(model4.device)
        torch.manual_seed(0); t0 = time.time()
        with torch.no_grad():
            y = model4.generate(**inputs, max_new_tokens=CAP[kind], do_sample=True, temperature=TEMP, top_p=TOP_P)[0, inputs["input_ids"].shape[1]:]
        full = len(y) >= CAP[kind] and kind != "letter"
        text = tok.decode(y, skip_special_tokens=True)
        thought, reply = (text.split("</think>", 1) if "</think>" in text else (text, "")) if kind == "thinking" else ("", text)
        if kind == "letter": reply = "Answer:" + reply
        L = None if full else letter(reply.strip())
        rec = {"id": c["id"], "split": c["split"], "group": c["group"], "kind": kind, "letter": L, "right": c["right"], "correct": L == c["right"],
               "tokens": int(len(y)), "tokens_in": int(inputs["input_ids"].shape[1]), "full": bool(full), "n_images": len(ims),
               "seconds": round(time.time() - t0, 1), "reply": reply.strip(), "thought": thought.strip()}
        with open(OUT, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(todo)}] {c['id']:>6} {kind:8s} {L or '?'} (right {c['right']}) {rec['tokens']:>5} tok "
              f"{'CUT ' if full else ''}{rec['seconds']}s | total {(time.time() - t_all) / 3600:.1f} h", flush=True)
    print("RUN DONE")

if STEP == "report":
    import numpy as np
    A = collections.defaultdict(dict)
    for r in load(OUT): A[r["kind"]][r["id"]] = r
    print("| Version | Right | Tokens written | Input tokens | No letter | Cut off |\n|:--|--:|--:|--:|--:|--:|")
    for k in CAP:
        q = list(A[k].values())
        if q: print(f"| {k} | {np.mean([r['correct'] for r in q]):.1%} ({len(q)}) | {np.mean([r['tokens'] for r in q]):,.0f} | "
                    f"{np.mean([r['tokens_in'] for r in q]):,.0f} | {sum(r['letter'] is None for r in q)} | {sum(r['full'] for r in q)} |")
    T = []
    for other in ("short", "letter"):
        I = sorted(set(A["thinking"]) & set(A[other]))
        if not I: continue
        up = sum(A["thinking"][i]["correct"] and not A[other][i]["correct"] for i in I)
        dn = sum(A[other][i]["correct"] and not A["thinking"][i]["correct"] for i in I); m = up + dn
        p = min(1, 2 * sum(comb(m, j) for j in range(min(up, dn) + 1)) / 2 ** m) if m else 1.0
        T.append([other, len(I), 100 * (up - dn) / len(I), up, dn, p])
    adj, top = {}, 0
    for i, j in enumerate(sorted(range(len(T)), key=lambda j: T[j][5])): top = max(top, min(1, T[j][5] * (len(T) - i))); adj[j] = top
    for j, t in enumerate(T):
        print(f"thinking - {t[0]}: {t[2]:+.1f} points on {t[1]}, better {t[3]}, worse {t[4]}, p {t[5]:.4f}, corrected {adj[j]:.4f}")
    ok = len(T) == 2 and all(t[2] >= 5 and adj[j] < 0.05 for j, t in enumerate(T))
    print("THINKING HELPS on brain scans" if ok else "thinking help NOT SHOWN on brain scans")
    for g in ("MRI", "CT", "CT+MRI"):
        I = [i for i in A["thinking"] if A["thinking"][i]["group"] == g and i in A["short"] and i in A["letter"]]
        if I: print(f"described only, {g} ({len(I)} cases): " + ", ".join(f"{k} {np.mean([A[k][i]['correct'] for i in I]):.1%}" for k in CAP))
    fin = [i for i in A["thinking"] if not A["thinking"][i]["full"] and i in A["short"]]
    if fin:
        print(f"described only, thinking finished ({len(fin)} cases): thinking {np.mean([A['thinking'][i]['correct'] for i in fin]):.1%}, "
              f"short {np.mean([A['short'][i]['correct'] for i in fin]):.1%}")
