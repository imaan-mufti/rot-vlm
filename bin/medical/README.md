# Medical images: reasoning reuse on radiology cases

Thesis II exploration, from 14 December 2026. The Thesis I idea (reuse a thinking VLM's **own** reasoning, selected word
for word and never rewritten) moved to radiology cases from MedThinkVQA.

**Current goal (since the 19 Dec supervisor meeting):** memory that transfers to a **new patient in a new session** and
makes a thinking VLM use **fewer thinking tokens at the same accuracy**. Memory for the same image is effectively a
multi-turn conversation (KV cache), so it no longer counts as the target.

Main model: **Qwen/Qwen3-VL-4B-Thinking**. Settings are listed in [`SETTINGS.md`](../../SETTINGS.md).

## Experiments

Each folder holds the cells (run in Colab or Kaggle, in the order of their `med` number) and a README with the
question, the method, the result and where the result files are. Result files are in
[`results/medical/`](../../results/medical/) under the same folder name.

| # | Folder | Question | Result |
|---|---|---|---|
| 01 | [`01_vqarad_screen`](01_vqarad_screen/) | Do simple medical VQA questions need long thinking? | No: 100–700 tokens. Dropped |
| 02 | [`02_stepcot_chain`](02_stepcot_chain/) | Does memory of Steps 1–6 help Step 7 in a diagnostic chain? | No: warm-ups wrong, own memory 0/6; "gold" 4/6 was leakage |
| 03 | [`03_medthinkvqa_screen`](03_medthinkvqa_screen/) | Is MedThinkVQA hard enough? | Yes: median 2,590 tokens on 6 patients. Chosen |
| 04 | [`04_warmup_wording`](04_warmup_wording/) | How should warm-up questions be worded? | History + "what does it show"; checklist for the missing fact |
| 05 | [`05_medgemma`](05_medgemma/) | Does a medical model think differently? | MedGemma 2 thinks ~2.4× longer |
| 06 | [`06_pancreas_memory`](06_pancreas_memory/) | Same-image memory on the pancreas patient | 0/3 in every condition: evidence not visible to the model |
| 07 | [`07_kidney_memory`](07_kidney_memory/) | Same-image memory and the RoT graph on the kidney patient | 0/6 → 4/6 (own thinking, expert findings, RoT Walk F) |
| 08 | [`08_where_thinking_goes`](08_where_thinking_goes/) | Which parts of thinking take the tokens? | Image 29%, loops 21%, textbook rules 17% |
| 09 | [`09_cross_patient_procedure`](09_cross_patient_procedure/) | Does a reusable procedure help new patients? | No: 1/14 fixed, longer thinking; facts from another patient hurt |
| 10 | [`10_medxpertqa_screen`](10_medxpertqa_screen/) | Is MedXpertQA MM a better dataset? | No: 4B and 8B both 1/10. Dropped |
| — | [`brain_mri/`](brain_mri/) | **All brain MRI tasks (from 22 Dec), one folder each:** | see its README |
| | [`01_finding_patients`](brain_mri/01_finding_patients/) | Find brain-MRI targets and same-disease sources | 37 toxic/metabolic patients: 20 sources, 13 targets |
| | [`02_same_disease_memory_pilot`](brain_mri/02_same_disease_memory_pilot/) | Does same-disease own thinking help new patients? | 5/12 → 8/12 (also masked); placebo 2/12, other disease 1/12. Upper bound, 4 patients |
| | [`03_does_thinking_help`](brain_mri/03_does_thinking_help/) | Does thinking help on brain scans? | 105 cases: letter 47%, short 44%, thinking 48%. Not shown |
| | [`04_memory_in_prompt`](brain_mri/04_memory_in_prompt/) | Does looping stop with memory in the prompt? | Yes: 0/36 token-limit runs (was 12/36) |
| | [`05_8b_model_check`](brain_mri/05_8b_model_check/) | Is 8B good enough (≥ 17/50)? | Running (due 5 Jan) |

## What we know so far

1. Reuse needs evidence the model can see (06) and correct warm-ups (02).
2. A reusable procedure does not fix answers; the bottleneck is knowledge or perception (09).
3. The model's own correct thinking about the **same disease** helps a new patient, even with the disease name hidden,
   while unrelated text does not (12). On one case it cut thinking about 3× at equal accuracy.
4. Unrelated or wrong memory is not free: it often makes the model loop to the token cap (12).

## Next

- Retrieval **without the answer key**: build memory for each of the 5 answer options and test whether the right one helps.
- First find cases where thinking actually helps (thinking on vs off), then test memory there against full thinking and
  no thinking (see Atique's tests 012–015 in `atique-ahmad-01/PatternDistill`).
- More patients, the corrected images (MedThinkVQA-FullView), and settings shared with Atique.
- Compare verbatim selected sentences with model-written notes (e.g. MedExpMem-style) on accuracy **and** tokens.

## Data and licence

Images and case text are from **MedThinkVQA** (`bio-nlp-umass/MedThinkVQA`, built from Eurorad teaching cases),
licensed **CC BY-NC-SA 4.0**: research and education only. No images are stored in this repository; the cells download
each case from Hugging Face. Result files contain model outputs about those cases, and some screening records include
the dataset's radiologist captions.

**Dataset update (29 Dec 2026):** the MedThinkVQA team released **MedThinkVQA-FullView** (uncropped images; 19
misassigned images removed) and withdrew Eurorad cases published before 6 July 2015. The public release now has 2,917
training and 552 test cases. All experiments above used the **first release**; some of their cases may no longer be
public. Use FullView for new experiments and always report the dataset version.
