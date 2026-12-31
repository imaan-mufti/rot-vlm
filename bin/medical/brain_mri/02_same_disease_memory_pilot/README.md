# 02 · Same-disease memory pilot (24–25 Dec 2026)

**Question:** does the model's own correct thinking from **other patients with the same disease** help a new patient it
gets wrong, and does it shorten the thinking?

**Patients** (MedThinkVQA train, brain MRI): 4 targets that were wrong in both screen runs, each with same-family sources
that were right in both runs.

| Target | Diagnosis | Sources |
|---|---|---|
| 19318 | Wernicke encephalopathy | 11799, 12309, 16152, 4664, 8656 |
| 17237 | Chemotherapy-induced atypical PRES | 13395, 17038, 18045 |
| 6816 | Leigh syndrome (adult) | 13090, 9584 |
| 14484 | Metronidazole encephalopathy | 13907 (isoniazid dentate toxicity) |

**Building the memory (`med27b`, CPU).** Sentences are selected from the sources' correct thinking, never reworded:
6–40 words; no patient-specific, option or hedge words; no leading It/That/This; no other disease names (rule 1);
needs a finding/cause/symptom word; with 2+ sources every finding word must appear in another source (rule 2); up to 5
sentences, each adding a new finding word. *Masked* = disease name → "this condition" ("a drug" for isoniazid).

**Conditions (`med28`, GPU)**, 3 seeds each, 60 runs. Memory inserted right after `<think>`: *"Before looking at this
patient, here is what I learned from earlier cases I got right: [memory] These are general facts, not findings from
this patient's images. Now for this patient. First,"*

| Condition | Memory |
|---|---|
| none | nothing |
| same | same-disease memory, names kept |
| masked | same memory, disease names hidden |
| other_family | another disease's memory |
| placebo | railway-station text of equal length |

Settings: Qwen3-VL-4B-Thinking, float16, temperature 0.6, top-p 0.95, ≤ 8,192 new tokens, images labelled "Image k:",
case under ~12,000 image tokens, strict "Final answer: X" parser; a run that hits the cap counts as wrong.

**Result**

| Condition | Right of 12 | Hit the cap |
|---|---|---|
| none | 5 | 0 |
| same | **8** | 4 |
| masked | **8** | 3 |
| other_family | 1 | 5 |
| placebo | 2 | 7 |

- Same/masked vs placebo: Fisher p = 0.04; vs other_family p = 0.01; vs none p = 0.41.
- **PRES:** 0/3 without memory → 3/3 same, 2/3 masked.
- **Wernicke:** already 3/3 without memory under these settings, but masked memory cut the median from 3,739 to 1,253
  tokens and waits from 17–36 to 0–3.
- **Metronidazole:** masked ("a drug…") 3/3 at 1,600 tokens; named ("isoniazid…") hit the cap 3/3. The capped runs never
  mention isoniazid; they loop re-reading the scans. Why the two versions differ is open.
- **Leigh:** helped only with the name kept (2/3).

**Caveats:** only 4 patients (the p-values treat 12 runs as independent); an **upper bound**, because sources were
chosen with the target's known diagnosis; the baseline moved from the screen (Wernicke and metronidazole were right
without memory here); masking is partial ("thiamine deficiency", "mitochondrial disorder" still hint at the disease).

| File | What it does |
|---|---|
| `med27b_build_memories.py` | build and print the memories (CPU) |
| `med28_memory_pilot.py` | the 60 runs (resumes after a disconnect) |
| `med28b_export_bundle.py` | pack runs, memories and scans into one file for the trace page |

Results: [`results/medical/brain_mri/02_same_disease_memory_pilot/`](../../../../results/medical/brain_mri/02_same_disease_memory_pilot/):
`summary.csv`, `pilot_memories.json`, `memory_pilot_qwen4b.jsonl` (every run with its memory and full thinking). Scans
are not stored here. Write-up: claude.ai doc "Same-disease memory pilot"; trace viewer: "Same-disease memory traces"
(both private).

**Update, 31 Dec 2026 (December 2026 release of FullView).** Patient 6816 (Leigh) has been withdrawn, so it is left out of
the repeat in [`04_memory_in_prompt`](../04_memory_in_prompt/) and not replaced. Of the 11 past patients the memories were
built from, 5 are withdrawn: 4664, 8656, 9584, 11799, 12309. Only the Wernicke memory (19318) uses their text (4 of its
5 sentences, from 11799 and 12309). The memory text is kept the same for the repeat, so the comparison is fair; withdrawn
cases will not go into the final memory bank. The runs above used the old release.
