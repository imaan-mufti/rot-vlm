# Retrieval of Thought for Vision-Language Models

**Reusing a thinking VLM's own reasoning: first on maths and physics images, now on medical images**

Imaan Mufti

---

## The idea in one paragraph

Thinking VLMs such as Qwen3-VL-8B-Thinking write thousands of reasoning tokens for every question. When several
questions are asked about the **same image**, most of that reasoning repeats: reading the figure, recalling the same
law, deriving the same intermediate facts. This project stores the model's **own verbatim reasoning** from earlier
questions about an image as a memory, retrieves the relevant part for a new question, and gives it back to the model,
either in the prompt or inside its `<think>` block. Nothing in the memory is written by another model or by hand. It is
selected from the model's own traces. The main baseline is Retrieval-of-Thought (RoT, Ahmed et al., ICLR 2026),
which is implemented here and adapted to images.

## Main findings so far (Qwen3-VL-8B-Thinking)

| Finding | Evidence |
|---|---|
| Questions about one image share most of their reasoning | the same 5-step chain appears in ~90% of 33 baseline runs over 10 questions |
| Memory in the **prompt** recovers accuracy | hardest question F7: 2/6 → 5–6/6 with every memory format |
| Memory inside **`<think>`** is unreliable | 1–4/6 on F7, even with a bridge sentence and even when the memory states the answer |
| The saving depends on **coverage** | a trace covering the force step: 1,861 generated tokens, 6/6, vs. 4,320 tokens and 3/6 without it |
| Short notes generalise across images | 7 MMMU Physics images: 28/28 correct (no memory: 24/28), lower cost on 4/7 |
| RoT as published underperforms on own-reasoning memory | 22–23/28; embeddings treat "left" and "right" as the same step (fixed with a grounding check) |

Full results, tables and analysis: [`docs/Thesis_I_Proposal_Imaan_Mufti.pdf`](docs/Thesis_I_Proposal_Imaan_Mufti.pdf).

## Medical images (Thesis II, from Dec 2026)

The idea moved to radiology cases (MedThinkVQA). Model: Qwen3-VL-4B-Thinking. Every experiment has its own folder with
the code, a README and its results: see [`bin/medical/README.md`](bin/medical/README.md).

| Finding | Evidence |
|---|---|
| Simple medical VQA leaves nothing to save | VQA-RAD: 100–700 thinking tokens per question (01) |
| Reuse needs visible evidence | Pancreas case: 0/3 in every condition, even with the expert's findings as memory (06) |
| Own memory fixes a model that is always wrong on the same image | Kidney case: 0/6 → 4/6 with own thinking, expert findings or the RoT graph (07) |
| Where the thinking goes | Reading the image 29%, loops 21%, textbook rules 17%, left/right <1% (08) |
| A reusable procedure does not transfer | 11 patients: 1/14 wrong answers fixed, longer thinking (09) |
| Same-disease own thinking transfers to new patients | 4 brain-MRI patients: 5/12 → 8/12, also with the disease name hidden; placebo 2/12, other disease 1/12; one case 3× fewer tokens (12, upper bound) |

**Current goal:** memory that transfers to a **new patient in a new session** and cuts thinking tokens at the same
accuracy, built from the model's own correct thinking. Run settings: [`SETTINGS.md`](SETTINGS.md).

## Repository layout

```
src/            core methods (importable)
  rot.py          Retrieval-of-Thought: templates, thought graph, traversal, the paper's prompts, grounding check
  scoring.py      strict answer parsing used for every reported number
lib/            shared utilities
  vlm.py          model loading and gen_img(): one seeded run, optional <think> prefill, token counting
  data.py         loading MMMU items as (image, prompt, gold)
bin/            experiment code
  00_setup.py … 21_show_inserted_text.py   Thesis I (physics images), numbered in the order they were run
  archive/        earlier Thesis I exploration, not used for any reported number
  medical/        Thesis II (radiology): one folder per experiment, 01_vqarad_screen … 10_medxpertqa_screen, then brain_mri/ (all brain MRI tasks),
                  each with its Colab/Kaggle cells and a README (question, method, result, files)
results/        run logs (JSONL/CSV); results/medical/ mirrors the folders of bin/medical/
docs/           Thesis I document (PDF) and its LaTeX source; EXPERIMENTS.md maps scripts to results
tests/          unit tests for the RoT implementation (CPU, no model needed)
notebooks/      Colab notebook that runs the Thesis I scripts
SETTINGS.md     model, sampling, image and parsing settings for every experiment
```

## How to run

Requirements: a GPU with at least 24 GB of memory for the 8B model (experiments used an NVIDIA A100 in Google Colab).

```bash
git clone https://github.com/imaan-mufti/rot-vlm.git
cd rot-vlm
pip install -r requirements.txt
python tests/test_rot.py          # 16/16 checks, CPU only
```

In Colab (see `notebooks/run_in_colab.ipynb`):

```python
%cd rot-vlm
%run -i bin/00_setup.py                    # mounts Drive, loads Qwen3-VL-8B-Thinking
%run -i bin/14_multi_image.py              # e.g. the multi-image study
%run -i bin/15_retrieval_of_thought.py     # RoT (set RUN_GPU = True inside to generate)
```

Every script appends one JSON line per run to `rot_onebyone/` and copies it to Drive, so rerunning after a
disconnect skips finished runs. Seeds are fixed (`torch.manual_seed`); the generation cap is 12,288 tokens.

## Status

- **Thesis I (Dec 2026):** proof of concept complete: single-image study, five memory formats, two placements,
  generalisation to seven images, RoT baseline with tests, scoring audit.
- **Medical (Dec 2026):** dataset screening (VQA-RAD, Step-CoT, MedThinkVQA, MedXpertQA); same-image memory on two
  patients; analysis of where the thinking goes; cross-patient procedure test; brain-MRI screen; same-disease memory
  pilot.
- **Next:** retrieval without the answer key (memory for each answer option); cases where thinking actually helps
  (thinking on vs off); more patients on MedThinkVQA-FullView; settings shared with the collaborator's experiments;
  verbatim selected sentences vs model-written notes; literature review.

## Data

Medical cases are from MedThinkVQA (`bio-nlp-umass/MedThinkVQA`, Eurorad teaching cases), CC BY-NC-SA 4.0,
research and education only. No images are stored in this repository. In December 2026 the dataset was revised
(MedThinkVQA-FullView; pre-July-2015 Eurorad cases withdrawn); the experiments so far used the first release.

## Citation of the baseline

Ahmed, A., Khan, A. A., Ahmad, A., Di, S., Liu, Z., Anwar, A. *Retrieval-of-Thought: Efficient Reasoning via Reusing Thoughts.* ICLR 2026. arXiv:2509.21743.
