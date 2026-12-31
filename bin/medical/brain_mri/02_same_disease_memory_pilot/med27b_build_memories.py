# med27b - build the pilot memories (CPU only, no model, ~5 seconds)
# Reads the toxic/metabolic screen traces, picks memory sentences from the
# SOURCE patients' correct thinking (selection only, words never changed),
# prints them for us to read, and saves them for the GPU cell.
import json, os, re
from collections import defaultdict

# ---------- 1. load the 74 toxmet runs saved by med26 ----------
cands = []
if "D" in globals():
    cands += [os.path.join(D, "brain_mri", "toxmet_screen_qwen4b.jsonl"),
              os.path.join(D, "toxmet_screen_qwen4b.jsonl")]
cands += ["/content/drive/MyDrive/rot_med/brain_mri/toxmet_screen_qwen4b.jsonl"]
PATH = next((p for p in cands if os.path.exists(p)), None)
assert PATH, f"screen file not found, tried: {cands}"
runs = [json.loads(l) for l in open(PATH) if l.strip()]
print("loaded", len(runs), "runs from", PATH)
print("fields in one run:", list(runs[0].keys()))

def get(r, *names):
    for n in names:
        if n in r and r[n] is not None:
            return r[n]
    return None
def case_of(r):  return str(get(r, "case", "case_id", "id", "cid", "title")).replace("Case number", "").strip()
def think_of(r): return get(r, "thinking", "think", "reasoning", "trace") or ""
def is_right(r):
    v = get(r, "correct", "is_correct", "right", "ok")
    if v is not None:
        return bool(v)
    p, g = get(r, "pred", "answer", "letter"), get(r, "gold", "label", "correct_answer")
    return p is not None and str(p).strip().upper() == str(g).strip().upper()

# ---------- 2. the pilot: 4 targets and where their memory comes from ----------
PILOT = {
    "19318": dict(family="wernicke", sources=["11799", "12309", "16152", "4664", "8656"]),
    "17237": dict(family="pres",     sources=["13395", "17038", "18045"]),
    "6816":  dict(family="leigh",    sources=["13090", "9584"]),
    "14484": dict(family="drug",     sources=["13907"]),
}
# control: give each target the memory of a DIFFERENT family
OTHER_FAMILY = {"19318": "17237", "17237": "6816", "6816": "19318", "14484": "17237"}

# ---------- 3. word lists ----------
# disease names. A sentence naming a disease that is NOT the source's own is dropped (rule 1)
DIS = {
    "wernicke": r"wernicke|korsakoff",
    "pres": r"\bpres\b|\bpree\b|posterior reversible",
    "leigh": r"\bleigh",
    "mito": r"mitochondri|complex ?(?:1|i)\b",
    "isoniazid": r"isoniazid",
    "melas": r"\bmelas\b|\bmerrf\b",
    "metronidazole": r"metronidazole|ornidazole",
    "mbd": r"marchiafava|bignami|\bmbs\b|\bmbd\b",
    "ods": r"myelinolysis|\bcpm\b|\bods\b|osmotic",
    "ms": r"multiple sclerosis|\bms\b",
    "infection": r"enterovir|encephalitis|meningo|\bhse\b|herpes|\bpml\b|progressive multifocal|viral",
    "adem": r"\badem\b",
    "vascular": r"stroke|infarct|ischemi|hemorrhag|haemorrhag|vasculitis|thrombos|\bdcvt\b|venous|percheron",
    "hypoxic": r"hypoxi|asphyxia|\bhie\b",
    "hypoglycemia": r"hypoglyc",
    "tumour": r"lymphoma|tumou?r|neoplas|glioma|medulloblastoma|metasta",
    "b12": r"\bb12\b|cobalamin",
    "other": r"wilson|uremi|disequilibrium|\bdds\b|methanol|carbon monoxide|\bco poisoning|biotin|slc19a3|fazekas|\bmers\b|resles",
}
ALLOWED = {"wernicke": {"wernicke"}, "pres": {"pres"}, "leigh": {"leigh", "mito"}, "drug": {"isoniazid"}}

# names hidden in the "masked" condition
MASK = {
    "wernicke": (r"wernicke(?:'s|\u2019s)?(?:[- ]korsakoff)?(?:\s+encephalopathy)?|korsakoff\w*", "this condition"),
    "pres": (r"posterior reversible encephalopathy(?: syndrome)?(?: \((?:pres|pree)\))?|\bpres\b|\bpree\b", "this condition"),
    "leigh": (r"leigh(?:'s)?(?: syndrome| disease)?", "this condition"),
    "drug": (r"isoniazid", "a drug"),
}

# finding / cause / symptom words. A sentence needs at least one to count as knowledge
TERMS = {
    "thalamus": r"thalam", "mammillary": r"mam+il+ary", "periaqueductal": r"periaqueductal",
    "midbrain": r"midbrain|tect(?:al|um)", "brainstem": r"brain ?stem", "dentate": r"dentate",
    "cerebellum": r"cerebell", "basal ganglia": r"basal ganglia", "putamen": r"putam",
    "splenium": r"splen", "corpus callosum": r"corpus callosum", "pons": r"\bpons\b|pontine",
    "hippocampus": r"hippocamp", "posterior": r"posterior|parieto-?occipital", "occipital": r"occipital",
    "parietal": r"pariet", "white matter": r"white matter|leukoencephalopathy", "cortex": r"cortex|cortical",
    "edema": r"vasogenic|edema|oedema", "lactate": r"lactate|lactic", "thiamine": r"thiamine|vitamin b1",
    "hypertension": r"hypertensi|blood pressure", "renal": r"renal|kidney|dialysis",
    "chemotherapy": r"chemotherap|immunosuppress|immunotherap", "alcohol": r"alcohol",
    "malnutrition": r"malnutrition|hyperemesis", "regression": r"regression|developmental",
    "ataxia": r"ataxi|tremor", "confusion": r"confus", "ophthalmoplegia": r"ophthalmopleg",
    "seizure": r"seizure", "headache": r"headache",
}
def terms_in(s): return {t for t, rx in TERMS.items() if re.search(rx, s, re.I)}

# talk about THIS patient / these images / options / hedges / the model's self-talk -> not reusable
SKIP = re.compile(r"\bimage\s*\d|\b(?:the|these|this) images?\b|\bimages? (?:show|here)|\barrows?\b|"
                  r"\bpatient\b|\bshe\b|\bhe\b|\bher\b|\bhis\b|\bhistory\b|\bhere\b|\bthis case\b|"
                  r"\boptions?\b|\banswer\b|\bquestion\b|\bdiagnosis is\b|"
                  r"\blikely\b|\bmaybe\b|\bmight\b|\bprobably\b|\bperhaps\b|\bpossibly\b|\bnot sure\b|"
                  r"\bwait\b|\blet'?s\b|\blet me\b|\bI (?:think|remember|need|will|should|am)\b|\bI'm\b|\?", re.I)
LETTER = re.compile(r"(?:^|[\s(])[B-E](?=[)\s,.:]|$)|^[A-E] (?:is|was|would)\b|\bOption [A-E]\b")  # case-sensitive
PRONOUN = re.compile(r"^(?:it|it's|it\u2019s|that|that's|that\u2019s|this|these|they|those|which)\b", re.I)
LEAD = re.compile(r"^(?:so|but|also|however|now|and|then|first|again|yes|okay|ok|well)\b[,:]?\s*", re.I)

def clean(s):
    s = s.strip().strip('"*-\u2022 ')
    for _ in range(2):
        s = LEAD.sub("", s)      # drop a leading "So,"/"But"/"Also," - the claim itself is untouched
    return s[:1].upper() + s[1:] if s else s

def check(s, fam):
    w = len(s.split())
    if w < 6 or w > 40:                          return "too short / too long"
    if SKIP.search(s) or LETTER.search(s):       return "about this patient, an option, or a hedge"
    if PRONOUN.match(s):                         return "starts with It/That/This (unclear what it means)"
    for name, rx in DIS.items():
        if name not in ALLOWED[fam] and re.search(rx, s, re.I):
                                                 return "rule 1: names another disease"
    if not terms_in(s):                          return "no finding / cause / symptom word"
    return None

PLACEBO = ("The railway station opened in 1862 and was rebuilt in brick after a fire. Trains to the coast leave "
           "from platform three every hour. The waiting room has wooden benches, a clock above the door and a "
           "small tea stall. Timetables are printed on yellow boards near the ticket office. During winter the "
           "early trains are often delayed by fog. The footbridge was repainted green last year. Porters used "
           "to carry luggage on iron trolleys along the platform. ")
def placebo(n_words):
    words = (PLACEBO * 10).split()[:n_words]
    return " ".join(words).rstrip(",") + ("" if words[-1].endswith(".") else ".")

# ---------- 4. build each target's memory ----------
memories = {}
for tgt, info in PILOT.items():
    fam, srcs = info["family"], info["sources"]
    reasons, per_src = defaultdict(int), {}
    print("\n" + "=" * 100)
    print(f"TARGET {tgt}  family={fam}  sources={srcs}")
    for src in srcs:
        texts = [think_of(r) for r in runs if case_of(r) == src and is_right(r)]
        if not texts:
            print(f"  !! no correct run found for source {src}")
        seen, keep = set(), []
        for t in texts:
            for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", t)):
                s = clean(s)
                if not s or s.lower() in seen:
                    continue
                seen.add(s.lower())
                why = check(s, fam)
                if why: reasons[why] += 1
                else:   keep.append(s)
        per_src[src] = keep

    # rule 2: with 2+ sources, keep a claim only if EVERY finding word in it is also used by another source
    support = defaultdict(set)
    for src, sents in per_src.items():
        for s in sents:
            for t in terms_in(s):
                support[t].add(src)
    multi = sum(1 for s in per_src.values() if s) >= 2
    pool = []
    for src, sents in per_src.items():
        for s in sents:
            ts = terms_in(s)
            if multi and any(len(support[t]) < 2 for t in ts):
                reasons["rule 2: claim only one source makes"] += 1
                continue
            pool.append((s, src, ts))

    # pick up to 5 sentences; each must add a finding word not covered yet (no repeats)
    pool.sort(key=lambda x: (-len(x[2]), -sum(len(support[t]) for t in x[2]), len(x[0].split())))
    chosen, covered = [], set()
    for s, src, ts in pool:
        if ts - covered:
            chosen.append((s, src))
            covered |= ts
        if len(chosen) == 5:
            break

    same = " ".join(s for s, _ in chosen)
    rx, rep = MASK[fam]
    masked = re.sub(rx, rep, same, flags=re.I)
    masked = re.sub(r"(^|[.!?]\s+)(this condition|a drug)", lambda m: m.group(1) + m.group(2).capitalize(), masked)
    n = len(same.split())
    memories[tgt] = dict(family=fam, sources=srcs, picked=chosen, same=same, masked=masked, placebo=placebo(n) if n else "")

    print("  dropped:", dict(reasons))
    print("  finding words agreed by 2+ sources:" if multi else "  (single source, rule 2 not possible)",
          sorted(t for t in support if len(support[t]) >= 2) if multi else "")
    print(f"\n  MEMORY ({n} words, {len(chosen)} sentences):")
    for i, (s, src) in enumerate(chosen):
        print(f"    {i+1}. [{src}] {s}")
    print(f"\n  MASKED: {masked}")

for tgt in memories:
    memories[tgt]["other_family"] = memories[OTHER_FAMILY[tgt]]["same"]

OUT = os.path.join(os.path.dirname(PATH), "pilot_memories.json")
json.dump(memories, open(OUT, "w"), indent=2, ensure_ascii=False)
print("\n" + "=" * 100)
print("saved ->", OUT)
print("conditions per target: none / same / masked / other_family / placebo")
print("other-family pairing:", OTHER_FAMILY)
