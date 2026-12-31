# MED STEP 26 (Qwen3-VL-4B-Thinking, L4): screen the TOXIC / METABOLIC brain-MRI cluster (train split), 2 seeds each.
# WHY: these conditions are told apart by the same reusable rules ("which deep brain area is damaged, on both sides"),
#      several diagnoses repeat (Wernicke x7, PRES x4, hypoglycaemia x3, Wilson x3, Leigh x3 ...), and the model
#      got 6 of 7 wrong in the first screen, with long thinking. This screen finds:
#        - SOURCE runs: correct answers -> the model's own correct reasoning to build memory from
#        - TARGET runs: wrong and/or long answers -> where memory could fix answers and save tokens
# Run in the SAME notebook after med25 (uses ds, meta, pool, grp, get_images, opt_text, letter, WAIT, D).
# RUN=False: prints the cluster grouped by disease. RUN=True: ~74 runs, about 2.5 h and ~5 units on an L4. Resumable.
import os, re, json, time, statistics as st, collections, torch
RUN, SEEDS, CAP = False, [0, 1], 8192
OUT26 = f"{D}/toxmet_screen_qwen4b.jsonl"
NOT_TOXMET = {"Case number 10900", "Case number 17716", "Case number 4821", "Case number 18147", "Case number 17935"}  # genetic/vascular/infectious
FAMILY = [("Wernicke", r"wernicke"), ("PRES", r"pres\b|posterior reversible"), ("hypoglycaemia", r"hypoglyc"),
          ("hypoxic-ischaemic", r"hypoxic"), ("Wilson", r"wilson"), ("Leigh / mitochondrial", r"leigh|mitochond|complex 1"),
          ("carbon monoxide", r"carbon ?monoxide|\bco poisoning"), ("methanol / alcohol", r"methanol|alcohol"),
          ("drug: dentate (metronidazole/ornidazole/isoniazid)", r"metronidazole|ornidazole|isoniazid"),
          ("myelinolysis", r"myelinolysis"), ("liver / ammonia", r"hepat|hyperammon"), ("other toxic", r".")]
def family(t): return next(name for name, p in FAMILY if re.search(p, t, re.I))
cluster = [i for i in grp if meta[i]["title"] not in NOT_TOXMET]
fam = collections.defaultdict(list)
for i in cluster: fam[family(meta[i]["correct_answer_text"])].append(meta[i]["title"].replace("Case number ", ""))
print(f"toxic/metabolic cluster: {len(cluster)} patients")
for name, cs in sorted(fam.items(), key=lambda x: -len(x[1])): print(f"  {len(cs):2d}  {name:50s} {cs}")

if RUN:
    from transformers import AutoProcessor
    try: from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError: from transformers import AutoModelForMultimodalLM as AutoVLM
    if "model4" not in globals():
        processor4 = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Thinking")
        model4 = AutoVLM.from_pretrained("Qwen/Qwen3-VL-4B-Thinking", dtype=torch.float16, device_map="auto").eval()
    done = {(x["title"], x["seed"]) for x in load(OUT26)}
    for i in cluster:
        r = ds[i]
        todo = [s for s in SEEDS if (r["title"], s) not in done]
        if not todo: continue
        imgs = get_images(r)
        if not imgs: print(f"{r['title']}: no images found, skipped"); continue
        content = []
        for k in range(len(imgs)): content += [{"type": "text", "text": f"Image {k + 1}:"}, {"type": "image"}]
        content.append({"type": "text", "text": f"These {len(imgs)} images are from one patient's radiology case.\nClinical history: {r['CLINICAL_HISTORY']}\n\n"
                        f"Question: What is the most likely diagnosis?\nOptions:\n{opt_text(r['options'])}\n\nEnd with one line: 'Final answer: <letter>'."})
        text = processor4.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        for seed in todo:
            inputs = processor4(text=[text], images=imgs, return_tensors="pt").to(model4.device)
            torch.manual_seed(seed); t0 = time.time()
            with torch.no_grad(): out = model4.generate(**inputs, max_new_tokens=CAP, do_sample=True)
            g = out[0][inputs["input_ids"].shape[-1]:]; dec = processor4.decode(g, skip_special_tokens=False)
            for t in ["<|im_end|>", "<|endoftext|>", "<think>"]: dec = dec.replace(t, "")
            th, ans = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
            pred = letter(ans) or letter(th[-400:])
            rec = {"title": r["title"], "row": i, "family": family(r["correct_answer_text"]), "seed": seed, "n_images": len(imgs),
                   "gold": r["correct_answer"], "answer_text": r["correct_answer_text"], "pred": pred, "right": pred == r["correct_answer"],
                   "total_tokens": int(g.shape[0]), "finished": bool(g.shape[0] < CAP), "waits": len(WAIT.findall(th)),
                   "seconds": round(time.time() - t0, 1), "thinking": th.strip(), "answer": ans.strip()}
            with open(OUT26, "a") as f: f.write(json.dumps(rec) + "\n")
            print(f"{r['title']:18s} s{seed} | {len(imgs)} img | {rec['total_tokens']:>5} tok | waits {rec['waits']:>3} | pred {pred or '?'} gold {rec['gold']} "
                  f"{'right' if rec['right'] else 'WRONG'}{'' if rec['finished'] else ' | CAP HIT'}")
            del inputs, out; torch.cuda.empty_cache()

    rs = load(OUT26); T = [r["total_tokens"] for r in rs]
    print(f"\nTOXIC/METABOLIC SCREEN: right {sum(r['right'] for r in rs)}/{len(rs)} runs | median {st.median(T):,.0f} tok | "
          f">=2500: {sum(t >= 2500 for t in T)}/{len(rs)} | median waits {st.median(r['waits'] for r in rs):.0f} | cap hits {sum(not r['finished'] for r in rs)}")
    R = [r["total_tokens"] for r in rs if r["right"]]; W = [r["total_tokens"] for r in rs if not r["right"]]
    if R and W: print(f"median tokens: right answers {st.median(R):,.0f} | wrong answers {st.median(W):,.0f}")
    print("\nBY DISEASE FAMILY (runs right / runs, median tokens)")
    for name in sorted({r["family"] for r in rs}, key=lambda n: -sum(r["family"] == n for r in rs)):
        x = [r for r in rs if r["family"] == name]
        print(f"  {name:50s} | {sum(r['right'] for r in x):2d}/{len(x):2d} | {st.median(r['total_tokens'] for r in x):>6,.0f} tok")
    print("\nPER PATIENT: SOURCE = right in both seeds, TARGET = wrong in both seeds")
    by = collections.defaultdict(list)
    for r in rs: by[r["title"]].append(r)
    for t, x in sorted(by.items(), key=lambda kv: (kv[1][0]["family"], kv[0])):
        n = sum(r["right"] for r in x); tag = "SOURCE" if n == len(x) else "TARGET" if n == 0 else "mixed"
        print(f"  {t:18s} | {x[0]['family'][:22]:22s} | right {n}/{len(x)} | {' '.join(str(r['total_tokens']) for r in sorted(x, key=lambda r: r['seed'])):>12s} tok | {tag:6s} | {x[0]['answer_text'][:45]}")
