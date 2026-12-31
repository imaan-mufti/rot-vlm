# MED STEP 30 (supervisor task 1, by 5 Jan): repeat experiment 12 with the memory IN THE PROMPT, not inside <think>.
# Supervisor's decision (31 Dec): only the 3 patients still public (6816 is withdrawn and is NOT replaced).
# Same memory text (pilot_memories.json), same seeds 0-2, same settings, same 4B model as med28.
# Only the 4 conditions with added text are run again: same / masked / other_family / placebo  -> 3 x 4 x 3 = 36 runs.
# Rule set before the run: "looping has mostly stopped" if 3 or fewer of the 36 runs hit the token limit
# (it was 12 of these 36 in med28). With 3 patients this test is about looping; it cannot prove that memory helps.
# The "none" runs from med28 are reused as the baseline (nothing was inserted there, so nothing changes).
#
# STEP = "check"  (CPU, ~5 min): are the patients still in MedThinkVQA-FullView (Dec 2026 release)?
# STEP = "sources"(CPU, ~5 min): are the PAST patients the memories were built from still in the release?
#                  (the text stays the same for this repeat; withdrawn ones must not go into the final memory bank)
# STEP = "run"    (GPU L4, ~1 h, resumable): the 36 runs, saved to Drive one by one.
# STEP = "report" (CPU): per patient and condition: right of 3, median tokens, token-limit runs; next to med28.
import json, os, re, time, statistics, collections
STEP = "check"
PATIENTS = ["17237", "19318", "14484"]          # 6816 withdrawn: left out, not replaced
CONDS = ["same", "masked", "other_family", "placebo"]
SEEDS, MAX_NEW, IMG_TOKEN_BUDGET, TEMP, TOP_P = [0, 1, 2], 8192, 12000, 0.6, 0.95
from google.colab import drive; drive.mount("/content/drive")
BASE = "/content/drive/MyDrive/rot_med/brain_mri"
MEM = json.load(open(f"{BASE}/pilot_memories.json"))
OLD = f"{BASE}/memory_pilot_qwen4b.jsonl"          # med28 (memory inside <think>)
OUT = f"{BASE}/memory_prompt_qwen4b.jsonl"         # med30 (memory in the prompt)
FULL = "bio-nlp-umass/MedThinkVQA-FullView"
def load(f): return [json.loads(l) for l in open(f) if l.strip()] if os.path.exists(f) else []

if STEP in ("check", "sources"):
    if STEP == "sources":
        used = {}                                              # past patient -> what its sentences went into
        for t, m in MEM.items():
            for src in m["sources"]: used.setdefault(src, set()).add(f"listed source for {t} ({m['family']})")
            for _, src in m.get("picked", []): used.setdefault(src, set()).add(f"its sentences are in the memory of {t}")
        other = {t: next(o for o in MEM if MEM[o]["same"] == MEM[t]["other_family"]) for t in MEM if MEM[t].get("other_family")}
        for t in PATIENTS:
            for _, src in MEM[other[t]].get("picked", []): used.setdefault(src, set()).add(f"used in the other_family memory of {t}")
        PATIENTS = sorted(used, key=int)
    from datasets import load_dataset
    found = {}
    for split in ("train", "test"):
        ds = load_dataset(FULL, split=split)
        meta = ds.remove_columns([c for c in ds.column_names if re.fullmatch(r"image_\d+", c)])
        for r in meta:
            cid = str(r["title"]).split()[-1]
            if cid in PATIENTS:
                paths = [r[c] for c in r if re.fullmatch(r"image_\d+_path", c) and r[c]]
                ok = bool(str(r.get("CLINICAL_HISTORY") or "").strip()) and bool(paths)
                found[cid] = (split, ok, len(paths), str(r["correct_answer"]).strip()[:1], r.get("correct_answer_text"))
    if STEP == "sources":
        print("\nPast patients behind the memories, in FullView (December 2026 release):")
        for p in PATIENTS:
            st = "NOT IN THE DATASET (withdrawn)" if p not in found else ("still public" if found[p][1] else "WITHDRAWN (row is empty)")
            print(f"  {p}: {st} | " + "; ".join(sorted(used[p])))
        gone = [p for p in PATIENTS if p not in found or not found[p][1]]
        print(f"\n{len(gone)} of {len(PATIENTS)} past patients withdrawn: {gone or 'none'}. Send this list to your supervisor.")
        print("(For this repeat the memory text stays the same; withdrawn ones must not go into the final memory bank.)")
    if STEP == "check":
        print("\nFullView (December 2026 release):")
        for p in PATIENTS:
            if p not in found: print(f"  {p}: NOT IN THE DATASET (withdrawn)"); continue
            sp, ok, n, a, t = found[p]
            print(f"  {p}: {'still public' if ok else 'WITHDRAWN (row is empty)'} | {sp} split | {n} images | answer {a} - {t} | memory family: {MEM[p]['family']}")
        bad = [p for p in PATIENTS if p not in found or not found[p][1]]
        print("\nAll are still public: you can run." if not bad else
              f"\n{len(bad)} patient(s) withdrawn: {bad}. Tell your supervisor BEFORE running.")

if STEP == "run":
    import torch
    from PIL import Image
    from datasets import load_dataset
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    MID = "Qwen/Qwen3-VL-4B-Thinking"
    if "model4" not in globals():
        model4 = Qwen3VLForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.float16, device_map="auto")
    proc = AutoProcessor.from_pretrained(MID); model4.eval()

    rows = {}                                              # the same rows as med28 (old release); FullView if it is gone
    for repo in ("bio-nlp-umass/MedThinkVQA", FULL):
        try:
            ds = load_dataset(repo, split="train")
            for i, t in enumerate(ds["title"]):
                cid = str(t).split()[-1]
                if cid in PATIENTS and cid not in rows: rows[cid] = dict(ds[i], _repo=repo)
        except Exception as e: print(f"{repo}: {type(e).__name__}")
        if len(rows) == len(PATIENTS): print("patients loaded from", repo); break
    assert len(rows) == len(PATIENTS), f"found only {list(rows)}"

    def images(r):
        from huggingface_hub import hf_hub_download
        cols = sorted((c for c in r if re.fullmatch(r"image_\d+", c)), key=lambda c: int(c.split("_")[1]))
        ims = []
        for c in cols:
            if r[c] is not None: ims.append(r[c].convert("RGB"))
            elif r.get(f"{c}_path"): ims.append(Image.open(hf_hub_download(r["_repo"], r[f"{c}_path"], repo_type="dataset")).convert("RGB"))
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

    # The ONLY change from med28: the memory sits in the user's message, before the question,
    # and the model's thinking starts empty (nothing is written inside <think>).
    def prompt(r, n, mem):
        note = ("Before this patient, here is what you worked out correctly in earlier cases. "
                "These are general facts, not findings from this patient's images:\n" + mem + "\n\n") if mem else ""
        return (f"These {n} images are from one patient's radiology case.\n\n"
                f"Clinical history: {r['CLINICAL_HISTORY']}\n\n" + note +
                f"Which is the most likely diagnosis?\n{opts_text(r['options'])}\n\n"
                "Think it through, then end with one line: 'Final answer: <letter>'")

    FINAL = re.compile(r"final answer\s*[:：]?\s*\**\s*[<\(\[]?\s*([A-E])\s*[\)\]>]?\s*(?:[.\s*]|$)", re.I)
    WAIT = re.compile(r"\b(?:wait|hmm|hold on|let me (?:re)?check|let's double[- ]check)\b", re.I)
    done = {(d["target"], d["condition"], d["seed"]) for d in load(OUT)}
    todo = [(t, c, s) for s in SEEDS for t in PATIENTS for c in CONDS if (t, c, s) not in done]
    print(f"{len(done)} runs saved, {len(todo)} to go")
    for i, (t, c, s) in enumerate(todo, 1):
        r = rows[t]; ims = images(r); mem = MEM[t][c]
        content = []
        for k, im in enumerate(ims, 1): content += [{"type": "text", "text": f"Image {k}:"}, {"type": "image", "image": im}]
        content.append({"type": "text", "text": prompt(r, len(ims), mem)})
        x = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[x], images=ims, return_tensors="pt").to(model4.device)
        torch.manual_seed(s); t0 = time.time()
        with torch.no_grad():
            y = model4.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP, top_p=TOP_P)[0, inputs["input_ids"].shape[1]:]
        gen = proc.decode(y, skip_special_tokens=True)
        thinking, _, answer = gen.partition("</think>")
        m = FINAL.findall(answer or thinking[-400:]) or FINAL.findall(gen)
        pred = m[-1].upper() if m else "?"; gold = str(r["correct_answer"]).strip().upper()[:1]
        rec = dict(target=t, family=MEM[t]["family"], condition=c, seed=s, placement="prompt", memory=mem, gold=gold, pred=pred,
                   right=pred == gold, tokens=int(len(y)), prompt_tokens=int(inputs["input_ids"].shape[1]), finished=len(y) < MAX_NEW,
                   waits=len(WAIT.findall(thinking)), seconds=round(time.time() - t0, 1), thinking=thinking, answer=answer)
        with open(OUT, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(todo)}] {t} {c:12s} seed {s}: pred {pred} gold {gold} {'RIGHT' if rec['right'] else 'wrong'} "
              f"{rec['tokens']} tok{' LIMIT' if not rec['finished'] else ''} {rec['waits']} waits {rec['seconds']}s")
    print("RUN DONE - set STEP = 'report'")

if STEP in ("run", "report"):
    new, old = load(OUT), load(OLD)
    def cell(rs):
        if not rs: return "-"
        return f"{sum(x['right'] for x in rs)}/{len(rs)} right, {int(statistics.median(x['tokens'] for x in rs))} tok, {sum(not x['finished'] for x in rs)} limit"
    G = collections.defaultdict(list)
    for d in old: G[("think", d["target"], d["condition"])].append(d)
    for d in new: G[("prompt", d["target"], d["condition"])].append(d)
    print("\nPer patient (each cell: right of 3, median generated tokens, runs that hit the 8,192 limit)")
    for t in PATIENTS:
        print(f"\n{t} ({MEM[t]['family']})")
        print(f"  {'none':12s} | no memory (med28)        : {cell(G[('think', t, 'none')])}")
        for c in CONDS:
            print(f"  {c:12s} | inside <think> (med28): {cell(G[('think', t, c)]):32s} | in the prompt (med30): {cell(G[('prompt', t, c)])}")
    print("\nAll 3 patients together")
    print(f"  {'none':12s} | {cell([d for d in old if d['condition'] == 'none' and d['target'] in PATIENTS])}")
    for c in CONDS:
        print(f"  {c:12s} | <think>: {cell([d for d in old if d['condition'] == c and d['target'] in PATIENTS]):32s} | prompt: {cell([d for d in new if d['condition'] == c])}")
    oldp = [d for d in old if d['condition'] != 'none' and d['target'] in PATIENTS]
    lt = sum(not d['finished'] for d in oldp); lp = sum(not d['finished'] for d in new)
    print(f"\nToken-limit runs with added text, same 3 patients: inside <think> {lt}/{len(oldp)}, in the prompt {lp}/{len(new)}")
    if len(new) == 36: print("LOOPING HAS MOSTLY STOPPED (3 or fewer)" if lp <= 3 else "looping has NOT mostly stopped (more than 3)")
