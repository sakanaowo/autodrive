# tagdrive

Turn raw multi-camera driving logs into training data for vision-language-action (VLA) driving models, in the style
of NVIDIA Alpamayo.

The pipeline:

1. normalises raw clips;
2. tags driving events (ego meta-actions, cut-ins);
3. builds two kinds of samples:
   - **phase 1**, learning to drive: camera images and the past trajectory, with the future trajectory as target;
   - **phase 2**, learning to explain: a Chain-of-Causation (CoC) sentence before the trajectory, labeled by a VLM
     and reviewed by a person.

A local web app shows every step on one canvas and covers reviewing labels and exporting datasets.

## Features

- **Preprocessing:** synchronised camera / NAV / calibration, ego-motion, meta-action tagging, and a cut-in tagger
  (detection + tracking + rules in metres) evaluated against human labels.
- **Training samples:**
  - trajectory tokenisation;
  - conversations in the Alpamayo 2 format;
  - a Qwen3-VL collate function with loss masks.
- **CoC labeling:**
  - keyframe selection;
  - VLM labeling and three-stage VLM validation (OpenAI Responses API);
  - human review.
- **Training:** smoke runs (QLoRA, small subset) and full fine-tuning code paths for both phases.
- **Web app:**
  - pipeline canvas with per-step metrics and checks;
  - CoC review and cut-in labeling forms;
  - dataset export;
  - VI / EN interface.
- **Reproducible runs:** each run lives in its own folder. `run.yaml` records what ran and what was reused, and a
  generated `README.md` sits next to every step.

## Requirements

- Python 3.12 (conda recommended)
- A clone of [NVlabs/alpamayo2](https://github.com/NVlabs/alpamayo2) next to this repository (trajectory tokens,
  conversation format)
- An NVIDIA GPU for the training steps; everything else runs on CPU
- Optional:
  - `ffmpeg` with libx264, for video playback in the web app;
  - `zenity` or `kdialog` on Linux, for native folder dialogs (falls back to tkinter);
  - Node.js, only to work on the frontend.

## Installation

```bash
conda create -n tagdrive python=3.12
conda activate tagdrive
pip install -e ".[dev,lidar,prep,coc,train,track,web]"
pip install -e ../alpamayo2
```

Optional dependency groups:

| Extra | For |
|---|---|
| `web` | the web app (no torch needed) |
| `prep` | raw clip → standard clip, samples |
| `lidar` | LiDAR-based ground height |
| `track` | the cut-in tagger (ultralytics, AGPL-3.0) |
| `coc` | CoC labeling through the OpenAI API |
| `train` | sample collation and training (QLoRA smoke runs also need `peft` and `bitsandbytes`) |
| `dev` | tests |

## Configuration

Copy the example environment file and fill in what you need:

```bash
cp .env.example .env
```

| Variable | Where | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | `.env` or shell | Paid CoC steps (P2.2, P2.3). All other steps work without it. |
| `TAGDRIVE_DATA` | shell | Data root. Defaults to `../data` next to the repository. `--data` overrides it. |

`.env` is git-ignored and never written by the code. A variable exported in the shell takes precedence over `.env`.

Step settings live in `configs/`:

| File | Settings |
|---|---|
| `prep.yaml` | clip preparation |
| `cut_in.yaml` | cut-in tagger |
| `coc.yaml` | CoC labeling model and prompts |
| `split.yaml` | train / val / test split |

### Data layout

```
data/
  raw/<clip>/          raw clips: CAMERA/, LIDAR_TOP/, OTHERS/ (NAV, IMU, vehicle CSVs), calibration
  hf/                  tokenizer and config files (Qwen3-VL processor, Alpamayo2-Super config.json)
  weights/             detector weights (yolo11s.pt)
  pipeline/<run-id>/   one run: run.yaml, steps.json, README.md, preprocess/, phase1/, phase2/
  exports/             exported datasets and their index
```

Data is never committed.

## Usage

### Web app

```bash
python scripts/serve_web.py
# or: python scripts/serve_web.py --data /path/to/data --port 8765
```

Open <http://127.0.0.1:8000>. The server only listens on localhost.

- **Run selector:** pick an existing run, or **Pipeline definition** to see every step with its inputs and outputs.
- **Node panel:** click a node to open it. **Overview** shows the step's goal, metrics and checks, **Data** draws
  its real outputs, and **Technical** lists files and the job log.
- **New run:** add a clip folder and create a run, then run the data steps from the canvas.
- **Review:** CoC labels are reviewed in P2.4, and cut-in segments are labeled in T3e.
- **Export:** export a dataset from E1 (phase 1) or E2 (phase 2). E1 opens once P1.2 has checked every sample.
- **Paid steps:** P2.2 and P2.3 always show a cost estimate and ask for confirmation before calling the API.

### Command line

Each block of the pipeline has one script. Run ids look like `2026-12-01_full` (date, a suffix, optional `_b`, `_c`
for later runs that day).

```bash
# preprocessing: T1 standard clip, T2 meta-action, T3 cut-in, T3e evaluation
python scripts/preprocess.py all --run 2026-12-01_full

# phase 1 samples and checks
python scripts/phase1.py p1.1 p1.2 --run 2026-12-01_full

# phase 2: keyframes, cost estimate (no API call), then the paid labeling steps
python scripts/phase2.py p2.1 --run 2026-12-01_full
python scripts/phase2.py p2.2 --run 2026-12-01_full --estimate
python scripts/phase2.py p2.2 p2.3 --run 2026-12-01_full --api

# after human review (phase2/04_human_review/review.yaml)
python scripts/phase2.py p2.4 p2.5 --run 2026-12-01_full
```

Run any script with `--help` to see its steps and options.

The scripts follow these rules:

- A step does not overwrite existing output unless you pass `--overwrite`.
- Files written by people (review and label files) are never overwritten.
- The API is called only with `--api`.

### Training

Training runs from the command line on a GPU machine:

```bash
python scripts/phase1.py p1.3 p1.4 p1.5 --run 2026-12-01_full --mode smoke
python scripts/phase2.py p2.6 p2.7 --run 2026-12-01_full --mode smoke
```

There are two modes:

- `--mode smoke` (the default): QLoRA 4-bit on a small evenly spaced subset, to check the pipeline end to end.
- `--mode full`: full fine-tuning on a region-based train split. For an 8B model this needs multi-GPU sharding
  (FSDP / ZeRO-3), which is not wired up yet.

## Project structure

```
configs/             step settings
scripts/             entry points: preprocess.py, phase1.py, phase2.py, serve_web.py
src/tagdrive/
  pipeline/          step table, run folders, one function per step
  data/              clip loaders (cameras, NAV, calibration, LiDAR)
  prep/              raw clip -> standard clip, samples, split
  taggers/, lane.py  meta-action and cut-in taggers, ego-lane boundaries
  evaluate.py        temporal IoU against human labels
  coc/               CoC labeling, validation, prompts
  train/             trajectory tokens, conversation, export, collate, training, figures
  server/            FastAPI backend of the web app (prebuilt frontend in server/static/)
web/                 React frontend
third_party/         vendored meta-action code from NVlabs/alpamayo-coc-autolabeler (Apache-2.0)
tests/               pytest suite
docs/                handoff and design documents
```

## Development

```bash
pytest
npm --prefix web ci
npm --prefix web test
npm --prefix web run build
npm --prefix web run dev
```

- `pytest` runs the Python tests.
- `npm --prefix web test` runs the frontend unit tests.
- `npm --prefix web run build` rebuilds `src/tagdrive/server/static/`. Commit the result.
- `npm --prefix web run dev` starts the frontend dev server.

## Documentation

- [`docs/training_handoff.md`](docs/training_handoff.md): sample format, export packages, and how to load samples
  for training.
- [`docs/labeling/cut_in.md`](docs/labeling/cut_in.md): cut-in labeling guideline.
- [`docs/ai/`](docs/ai/): requirements, design and plans of each feature.

## Acknowledgements

- Builds on [NVlabs/alpamayo2](https://github.com/NVlabs/alpamayo2) and
  [NVlabs/alpamayo-coc-autolabeler](https://github.com/NVlabs/alpamayo-coc-autolabeler) (Apache-2.0); see
  `third_party/alpamayo_coc/NOTICE.md`.
- The cut-in tagger uses [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). It is an optional
  extra.
