# Retrieval of Thought for Vision-Language Models: radiology

**Reusing a thinking VLM's own reasoning on medical images**

Imaan Mufti

---

## The idea in one paragraph

Thinking VLMs such as Qwen3-VL-Thinking write thousands of reasoning tokens for every radiology question. Much of that
reasoning is knowledge the model has already worked out correctly on earlier patients: what a disease looks like on
MRI, which findings separate it from similar diseases. This project stores the model's **own correct reasoning** from
past patients, selected word for word and never rewritten, and gives the relevant part back to the model when a new
patient arrives. The target is a memory that helps a **new patient in a new session** and makes the model use **fewer
thinking tokens at the same accuracy**. The main baseline is Retrieval-of-Thought (RoT, Ahmed et al., ICLR 2026).

**Planned method:** for a new patient, find the model's own correct past reasoning for **every answer option** and let
it compare each one against the scan, so the memory does not give away the answer.

## Main findings so far

Model: Qwen3-VL-4B-Thinking unless stated. Dataset: MedThinkVQA (Eurorad cases). Every experiment has its own folder
with the code, a README and its results: see [`bin/medical/README.md`](bin/medical/README.md).

| Finding | Evidence |
|---|---|
| Simple medical VQA leaves nothing to save | VQA-RAD: 100–700 thinking tokens per question ([01](bin/medical/01_vqarad_screen/)) |
| MedThinkVQA is hard enough to be worth it | median 2,590 thinking tokens on 6 patients ([03](bin/medical/03_medthinkvqa_screen/)) |
| Reuse needs evidence the model can see | Pancreas case: 0/3 in every condition, even with the expert's findings as memory ([06](bin/medical/06_pancreas_memory/)) |
| Own memory can fix a model that is always wrong on one image | Kidney case: 0/6 → 4/6 with own thinking, expert findings or the RoT graph ([07](bin/medical/07_kidney_memory/)) |
| Where the thinking goes | reading the image 29%, loops 21%, textbook rules 17% ([08](bin/medical/08_where_thinking_goes/)) |
| A general procedure does not transfer to new patients | 11 patients: 1/14 wrong answers fixed, longer thinking ([09](bin/medical/09_cross_patient_procedure/)) |
| **Same-disease own reasoning helps a new patient** | 4 brain-MRI patients: 5/12 → 8/12, also with the disease name hidden; placebo 2/12, other disease 1/12 (Fisher p = 0.04, 0.01). Upper bound: memory chosen knowing the diagnosis ([brain_mri/02](bin/medical/brain_mri/02_same_disease_memory_pilot/)) |
| Thinking alone does not beat a one-letter answer on brain scans | 105 cases: letter 47%, short 44%, thinking 48% (p = 0.34); errors look like reading the scan vaguely ([brain_mri/03](bin/medical/brain_mri/03_does_thinking_help/)) |
| **Memory belongs in the prompt, not inside `<think>`** | same 3 patients: token-limit runs 12/36 → 0/36; same-disease memory 9/9 right with about half the tokens of no memory ([brain_mri/04](bin/medical/brain_mri/04_memory_in_prompt/)) |
| Wrong-disease memory misleads | the model "sees" the findings the memory describes: 0/3 on two patients ([brain_mri/04](bin/medical/brain_mri/04_memory_in_prompt/)) |
| The 8B model is strong enough for the main test | 31/50 (62%) on 50 training patients from 10 body areas, no memory; target 17 ([brain_mri/05](bin/medical/brain_mri/05_8b_model_check/)) |

## Plan

**Decision on 5 January 2027:** continue only if the looping mostly stops (done: 0/36), memory helps when the disease
is right, and enough test patients have memory for at least 3 of their 5 answer options.

**If we continue:**
1. **Memory bank:** run the model on all 2,917 FullView training patients; keep a patient's reasoning only if three runs
   are all right (no lucky guesses). Withdrawn cases are never used.
2. **Main test (by 31 January):** about 150 test patients, each under six conditions:
   no memory · recalling each option's features without memory · **memory for every option (our method)** ·
   original RoT with one similar memory · wrong-disease memory · memory chosen with the answer (upper limit).
   Conditions 1 and 3 are also run without the images, to check the gain is not a text-only shortcut.
3. **Report:** accuracy (a run that hits the token limit counts as wrong), prompt tokens, generated tokens and time per question.
4. **Paper:** MICCAI, registration 11 February, paper 25 February 2027.

If memory does not help even with the right disease and in the prompt, the next direction is helping the model read
the scan: it does much better with the radiologist's written findings than with the images.

## Repository layout

```
bin/medical/                        experiment code, one folder per experiment, each with a README
  01_vqarad_screen … 10_medxpertqa_screen   dataset screening and first memory tests
  brain_mri/                         all brain MRI tasks, numbered in order
    01_finding_patients
    02_same_disease_memory_pilot
    03_does_thinking_help
    04_memory_in_prompt
    05_8b_model_check
results/medical/                    run logs (JSONL/CSV), same folder names as bin/medical/
SETTINGS.md                         model, sampling, image and parsing settings for every experiment
```

## How to run

The cells run in Google Colab (an L4 for the 4B model, an A100 for 8B). Each cell starts with a `STEP = ...` line that
chooses what it does, for example `"inspect"` or `"check"` (CPU), `"run"` (GPU) and `"report"` (CPU). Every run is saved
to Google Drive one line at a time, so rerunning after a disconnect continues where it stopped. The Hugging Face token
is read from a Colab secret, never written in the code.

**Settings** (from the memory pilot on): temperature 0.6, top-p 0.95, seeds 0–2, at most 8,192 new tokens, images
labelled "Image k:" and limited to about 12,000 image tokens per case, prompt ending "Final answer: <letter>", strict
answer reader. Full details: [`SETTINGS.md`](SETTINGS.md).

## Status (31 December 2026)

- **Done:** dataset screening (VQA-RAD, Step-CoT, MedThinkVQA, MedXpertQA); same-image memory on two patients; where
  the thinking goes; cross-patient procedure test; brain-MRI screen; same-disease memory pilot; thinking vs no thinking
  on brain scans; memory in the prompt (looping stopped); 8B model check.
- **Next:** shared code, model, memory format, scoring and settings across the team, checked on the same 10 patients;
  the 5 January decision; then the memory bank and the main test.

## Data

Medical cases are from MedThinkVQA (`bio-nlp-umass/MedThinkVQA`, Eurorad teaching cases), CC BY-NC-SA 4.0, research and
education only. No images are stored in this repository. In December 2026 the dataset was revised as
**MedThinkVQA-FullView** (2,917 train / 552 test; pre-July-2015 Eurorad cases withdrawn). Experiments up to
`brain_mri/02` used the first release; `brain_mri/03` and `05` use FullView; `brain_mri/04` repeats `02` with the same
first-release images (its 3 patients are still public in FullView). Scores from the two releases cannot be
compared, and every result names its release.

## Citation of the baseline

Ahmed, A., Khan, A. A., Ahmad, A., Di, S., Liu, Z., Anwar, A. *Retrieval-of-Thought: Efficient Reasoning via Reusing Thoughts.* ICLR 2026. arXiv:2509.21743.
