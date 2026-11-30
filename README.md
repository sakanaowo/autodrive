# tagdrive

Pipeline that turns raw VF fleet clips into Alpamayo-style training data (VinUni internship project). It has three
blocks: preprocessing (standard clip, meta-action, scenario tagger), phase 1 (learning to drive: images + past
trajectory -> future trajectory) and phase 2 (learning to explain: a Chain-of-Causation sentence before the trajectory).

## Setup

```bash
conda activate tagdrive
pip install -e ".[dev,lidar,prep,coc,train]"   # + [track] for detection/tracking (ultralytics, AGPL-3.0)
pip install -e ../alpamayo2                     # alpamayo2_super: trajectory tokens, conversation, action space
```

Training in mode `smoke` (QLoRA 4-bit) also needs `peft` and `bitsandbytes`, and a GPU. The CoC steps that call the
OpenAI API read `OPENAI_API_KEY` (exported, or in the git-ignored `.env`).

## Data layout

```
VF/data/
  raw/<clip>/          raw VF clips (8 cameras, LiDAR, NAV/IMU/vehicle CSV, calibration)
  hf/                  tokenizer / config files (Qwen3-VL-8B-Instruct, Alpamayo2-Super)
  weights/             yolo11s.pt
  pipeline/<run-id>/   one run: README.md, run.yaml, steps.json, preprocess/, phase1/, phase2/
```

A run id is `<YYYY-MM-DD>_<full|smoke>[_b..]`. The mode comes from the run id. Each step writes to its own folder,
with a generated `README.md` (inputs, what it does, outputs, embedded figures) that reads well in VS Code's
Markdown preview. `run.yaml` records, for each step, whether it ran (`run`, with date and commit), reused an earlier
output (`reuse`, with its source) or was skipped. `steps.json` is the step table in machine-readable form.
Paths inside a run are relative, so the whole `data/` tree can move to another machine. Set `$TAGDRIVE_DATA`
to use a data folder other than `VF/data`.

## Running

```bash
python scripts/preprocess.py all --run 2026-12-01_smoke             # T1 T2 T3 T3e (+ T4 in mode full)
python scripts/phase1.py all --run 2026-12-01_smoke                 # P1.1 ... P1.5
python scripts/phase2.py p2.1 --run 2026-12-01_smoke
python scripts/phase2.py p2.2 --run 2026-12-01_smoke --estimate     # cost of P2.2 + P2.3, no API call
python scripts/phase2.py p2.2 p2.3 p2.4 --run 2026-12-01_smoke --api   # PAID: OpenAI API
# a person fills phase2/04_human_review/review.yaml, then:
python scripts/phase2.py p2.5 p2.6 p2.7 --run 2026-12-01_smoke
```

Each script's docstring lists its steps and options (`--clips`, `--overwrite`, `--reuse-*`, `--pack-ids`,
`--init-from`, `--model`, `--steps`). Rules the code enforces:

- A step refuses to write over existing output unless `--overwrite`.
- Files written by a person (`preprocess/03_scenario_tagger/eval/human_labels/`, `phase2/04_human_review/review.yaml`)
  are never overwritten, not even with `--overwrite`.
- P2.2 and P2.3 call the paid API only with `--api`.
- `--reuse-*` copies a train / VLM output made elsewhere, after checking it matches the run's samples.
- Training steps (P1.3, P1.4, P2.6) need a GPU. Mode `smoke` trains QLoRA 4-bit on a small pack and is meant to
  memorise it, to show the flow works. Mode `full` does a full fine-tune in bf16 with the vision encoder at LR x 0.1,
  on the train split of T4. The code supports it, but it runs in a single process (an 8B model needs FSDP /
  ZeRO-3, not wired up yet).

## Steps

| Block | Steps |
|---|---|
| `preprocess/` | T1 standard clip, T2 meta-action, T3 cut-in tagger, T3e tagger vs human labels, T4 split (full only) |
| `phase1/` | P1.1 samples (+ `pack/` in smoke), P1.2 one sample as the model gets it, P1.3 stage 1 VLM, P1.4 stage 2 action expert, P1.5 figures |
| `phase2/` | P2.1 keyframes, P2.2 CoC by the VLM, P2.3 VLM validation, P2.4 human review, P2.5 samples, P2.6 training, P2.7 figures |

The full table (inputs, outputs, files to look at) is `src/tagdrive/pipeline/steps.py`, and the same table is
written to each run's `steps.json` and `README.md`. Design, decisions and the comparison with the outputs this
refactor replaced: `docs/ai/requirements/2026-11-28-feature-refactor.md`.

## Code

- `tagdrive.pipeline`: the step table, run folders, one function per step (`preprocess.py`, `phase1.py`, `phase2.py`).
- `tagdrive.prep`: raw clip -> standard clip (frame index per camera, egomotion, calibration, quality report),
  samples at any t0 (keys as `load_physical_aiavdataset` of NVlabs/alpamayo2), checks, split.
- `tagdrive.taggers`, `tagdrive.lane`, `tagdrive.evaluate`: meta-action, cut-in (detection + tracking + rules in
  metres), temporal IoU against human labels.
- `tagdrive.coc`: Alpamayo CoC auto-labeling (keyframes, VLM label, 3 validation stages, review file). Prompts are
  copied from the autolabeler so they can be edited: `src/tagdrive/coc/prompts/`.
- `tagdrive.train`: trajectory tokens, conversation, export, collate for Qwen3-VL, stage 1 / stage 2 / phase 2
  training, figures.

Sample format and how to load it for training: `docs/training_handoff.md`.

Mentor data and everything derived from it (images, indexes, outputs) stay outside git.
