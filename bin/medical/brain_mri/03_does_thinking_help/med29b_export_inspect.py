# MED STEP 29b (CPU, ~5 min): pack the brain-scan answers saved so far, for the 20-30 case inspection.
# For every case that has all three answers (letter, short, thinking) it saves:
#   the history, options, correct answer, the RADIOLOGIST'S FINDINGS and discussion (to check what is really visible),
#   each image's modality and caption, small copies of up to 8 images, and the three answers with the full thinking.
# Output: rot_med/brain_thinking/inspect_bundle.json  -> download it and upload it to Claude.
# The images stay private (MedThinkVQA is CC BY-NC-SA): do not put this file in the public repo.
import os, re, io, json, base64, collections
from google.colab import drive; drive.mount("/content/drive")
from datasets import load_dataset
from PIL import Image

REPO = "bio-nlp-umass/MedThinkVQA-FullView"
D = "/content/drive/MyDrive/rot_med/brain_thinking"
LIST, OUT, BUNDLE = f"{D}/cases_brain_mri_ct.json", f"{D}/answers_qwen4b.jsonl", f"{D}/inspect_bundle.json"
MAX_IMAGES, SIDE = 8, 384

cases = {c["id"]: c for c in json.load(open(LIST))}
A = collections.defaultdict(dict)
for line in open(OUT):
    r = json.loads(line); A[r["id"]][r["kind"]] = r
done = [i for i in A if len(A[i]) == 3]
print(f"{len(done)} cases have all three answers")

def small(v):
    if v is None: return None
    if isinstance(v, dict): v = Image.open(io.BytesIO(v["bytes"])) if v.get("bytes") else Image.open(v["path"])
    v = v.convert("RGB"); v.thumbnail((SIDE, SIDE))
    b = io.BytesIO(); v.save(b, "JPEG", quality=80); return base64.b64encode(b.getvalue()).decode()

out = []
for split in ("test", "train"):
    want = {i for i in done if cases[i]["split"] == split}
    if not want: continue
    ds = load_dataset(REPO, split=split)
    ids = [str(t).split()[-1] for t in ds["title"]]
    for row_i, cid in enumerate(ids):
        if cid not in want: continue
        r = ds[row_i]; c = cases[cid]
        n = len([k for k in r if re.fullmatch(r"image_\d+_path", k) and r[k]])
        imgs = []
        for k in range(1, n + 1):
            key = f"image_{k:02d}"
            if key not in r: continue
            imgs.append({"modality": r.get(f"{key}_modality"), "caption": r.get(f"{key}_caption"),
                         "jpg": small(r[key]) if len(imgs) < MAX_IMAGES else None})
        out.append({"id": cid, "split": split, "group": c["group"], "history": c["history"], "choices": c["choices"],
                    "right": c["right"], "answer_text": c.get("answer_text"),
                    "findings": r.get("IMAGING_FINDINGS"), "discussion": r.get("discussion"),
                    "icd_block": r.get("ICD Block"), "n_images": n, "images": imgs,
                    "answers": {k: {f: A[cid][k].get(f) for f in ("letter", "correct", "tokens", "full", "reply", "thought")}
                                for k in ("letter", "short", "thinking")}})
        print(f"  {cid} ({split}, {c['group']}): {n} images, thinking {'right' if A[cid]['thinking']['correct'] else 'wrong'}")

json.dump(out, open(BUNDLE, "w"), ensure_ascii=False)
print(f"\nsaved {len(out)} cases -> {BUNDLE} ({os.path.getsize(BUNDLE)/1e6:.1f} MB). Download it and upload it to Claude.")
