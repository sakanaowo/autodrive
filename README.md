# tagdrive

Pipeline that turns raw VF fleet clips into Alpamayo-style training data (VinUni internship project). It has three
blocks: preprocessing (standard clip, meta-action, scenario tagger), phase 1 (learning to drive: images + past
trajectory -> future trajectory) and phase 2 (learning to explain: a Chain-of-Causation sentence before the trajectory).

## Setup

```bash
conda activate tagdrive
# + [track] for detection/tracking (ultralytics, AGPL-3.0)
pip install -e ".[dev,lidar,prep,coc,train,web]"
# alpamayo2_super: trajectory tokens, conversation, action space
pip install -e ../alpamayo2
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

A run id is `<YYYY-MM-DD>_<suffix>[_b..]`. Runs created from the web use `_full`; older runs use `_smoke`. The
suffix is only part of the name: the data pipeline has no mode and always writes every sample, and the training
mode is the `--mode` option of the training steps (default `smoke`). Each step writes to its own folder,
with a generated `README.md` (inputs, what it does, outputs, embedded figures) that reads well in VS Code's
Markdown preview. `run.yaml` records, for each step, whether it ran (`run`, with date and commit), reused an earlier
output (`reuse`, with its source) or was skipped. `steps.json` is the step table in machine-readable form.
Paths inside a run are relative, so the whole `data/` tree can move to another machine. Set `$TAGDRIVE_DATA`
to use a data folder other than `VF/data`.

## Running

```bash
# T1 T2 T3 T3e
python scripts/preprocess.py all --run 2026-12-01_smoke
# P1.1 ... P1.5
python scripts/phase1.py all --run 2026-12-01_smoke
python scripts/phase2.py p2.1 --run 2026-12-01_smoke
# cost of P2.2 + P2.3, no API call
python scripts/phase2.py p2.2 --run 2026-12-01_smoke --estimate
# PAID: OpenAI API
python scripts/phase2.py p2.2 p2.3 p2.4 --run 2026-12-01_smoke --api
# a person fills phase2/04_human_review/review.yaml, then:
python scripts/phase2.py p2.5 p2.6 p2.7 --run 2026-12-01_smoke
```

Each script's docstring lists its steps and options (`--clips`, `--overwrite`, `--reuse-*`, `--pack-ids`,
`--init-from`, `--model`, `--steps`, `--mode`). Rules the code enforces:

- A step refuses to write over existing output unless `--overwrite`.
- Files written by a person (`preprocess/03_scenario_tagger/eval/human_labels/`, `phase2/04_human_review/review.yaml`)
  are never overwritten, not even with `--overwrite`.
- P2.2 and P2.3 call the paid API only with `--api`.
- `--reuse-*` copies a train / VLM output made elsewhere, after checking it matches the run's samples.
- Training steps (P1.3, P1.4, P2.6) need a GPU. The default `--mode smoke` uses 4-bit QLoRA for VLM training
  on a small subset. `--mode full` uses bf16 with the vision encoder at 0.1× the learning rate on the train split
  computed from clip regions with `configs/split.yaml`. Full fine-tuning of the 8B model needs FSDP or ZeRO-3,
  which is not wired up. P1.4 trains the action expert with the P1.3 VLM frozen in either mode.

## Web

The web app listens on `127.0.0.1`. See [Handoff to the mentor](#handoff-to-the-mentor) for the dependencies
needed to run the pipeline steps.

```bash
# http://127.0.0.1:8000
python scripts/serve_web.py
python scripts/serve_web.py --data /path/to/data --port 8765
```

- Choose **Pipeline definition** (Định nghĩa pipeline) in the **Run** selector to see the pipeline and its
  dependencies. Click a node to see the step's purpose, inputs, outputs and checks.
- Select a run by date and clip count. The canvas shows step status and failed checks. Select a node to open
  its panel and use the action at the top.
  - **Overview** (Tổng quan) starts with the step's purpose, input and output, followed by metrics and checks.
  - **Data** (Dữ liệu) shows clips, images, timelines or samples, depending on the step. Review CoC in P2.4
    after P2.3 and label cut-in segments in T3e.
  - **Technical** (Kỹ thuật) shows output files grouped by type, parameters and the log from the latest job.
- Click **New run** (Run mới) and tick the clips to include. Use **Add clip from folder…** (Thêm clip từ thư mục…)
  to browse for a new clip. Before linking the folder into `data/raw/`, the app checks for all 8 camera folders,
  a NAV CSV and calibration valid on the recording date. Click **Create run** (Tạo run) and follow the canvas.
- Click **Dataset export** in E1 or E2 to export every sample. E1 opens after P1.2 passes; until then the panel
  says why (P1.2 not run, out of date, or N samples with structural errors, listed in P1.2's Data tab). Runs made
  before 02/12 need one P1.2 rerun (structural check only, no API call). The dialog estimates the package size and
  lets you change the destination folder. The export history lists previous destinations.
- Folder selection uses the desktop dialog. On Linux, the app tries `zenity` first, then `kdialog` or
  `tkinter` if those tools are unavailable. On Windows, it uses `tkinter`. If the desktop dialog is unavailable,
  the app opens its built-in folder picker. Folders are accepted under your home or the data root, and also any
  folder you picked in the desktop dialog (for example an external drive).
- Use **VI / EN** in the top bar to switch languages. The browser remembers your choice and defaults to Vietnamese.
  Hover over terms with dotted underlines for definitions.

- The data root comes from `--data`, then `$TAGDRIVE_DATA`, then `VF/data` (`tagdrive.pipeline.default_data_root()`).
- The prebuilt frontend in `src/tagdrive/server/static/` runs offline. Node is only needed to develop `web/`
  (`npm --prefix web ci`, then `npm --prefix web run build`).
- Install **ffmpeg with libx264** (`pacman -S ffmpeg`, `apt install ffmpeg` or `brew install ffmpeg`) to watch video.
  The web transcodes MPEG-4 Part 2 video to H.264 on demand and caches it in `<run>/.web/cache/video/`.
- Use the mentor's own OpenAI key. Export `OPENAI_API_KEY` or put it in `tagdrive/.env` (git-ignored). In P2.2 or
  P2.3, click **Estimate cost** (Ước tính chi phí), check the run total and confirm with **Call API ({cost})**
  (Gọi API ({cost})), where `{cost}` is the displayed total. This runs both P2.2 and P2.3 (`store=False`). Other
  steps still work without a key.
- Run P1.3, P1.4, P1.5, P2.6 and P2.7 with the scripts under [Training](#training).

**Review files, sample packs and caches**

- `phase2/04_human_review/review.yaml` stores P2.4 reviews. The web saves one entry at a time and backs up the file
  to `04_human_review/.history/review_<time>.yaml` before each save. Saves return 409 while a job is running.
- `preprocess/03_scenario_tagger/eval/human_labels/<clip>.yaml` stores cut-in labels per clip. Before each save the
  web backs up the file, including comments, to `human_labels/.history/<clip>_<time>.yaml`. Re-run T3e to update
  TP / FP / FN.
- E1 and E2 write `<folder>/<run>_phase<N>_<YYYYMMDD-HHMMSS>/` and default to `data/exports/<run>/`. The index at
  `data/exports/index.jsonl` also records packages published in other folders. The package layout is in
  `docs/training_handoff.md`. `<run>/.web/` holds video and frame caches and job state.

The web saves both human-owned files via a temporary file and `os.replace`.

## Handoff

Sending this source code to the mentor raises no data issue: the data is on the mentor's side. Git holds no data
(`/data/` is ignored), and the web sends nothing out except P2.2 / P2.3 after the confirm.

### Install

```bash
conda create -n tagdrive python=3.12 && conda activate tagdrive
pip install -e ".[dev,lidar,prep,coc,train,track,web]"
# clone of github.com/NVlabs/alpamayo2 next to this repo
pip install -e ../alpamayo2
```

`[web]` alone is enough to start the server and to run the cheap steps that need no torch (it imports no torch). The
other extras are for running the steps: `[track]` brings ultralytics (AGPL-3.0), `[train]` and `[coc]` bring torch. Smoke
training also needs `peft` and `bitsandbytes`. `pip install -e ../alpamayo2` is required before P1.1 to P1.4 and
P2.5 / P2.6 (trajectory tokens, conversation, action space), also when only exporting packs from the web.

Files that are not in git, under the data root:

| File                                  | Used by                                                               |
| ------------------------------------- | --------------------------------------------------------------------- |
| `data/weights/yolo11s.pt`             | T3 cut-in tagger (YOLO11s)                                            |
| `data/hf/Qwen3-VL-8B-Instruct/`       | tokenizer + processor (no weights needed) for P1.1, P1.2, pack export |
| `data/hf/Alpamayo2-Super/config.json` | trajectory tokenizer config                                           |

Exported packs point their trajectory tokenizer config at `data/hf/...`, so the training machine needs `data/hf/`
too (keep the same relative layout next to the pack).

### Calibration

Calibration is shared per vehicle and split into periods by date: `Calibration_params/<vehicle>_Extrinsics_By_Dates.json`
holds `periods` with `[valid_from, valid_to)`. VF6*01 has one period, `2026-02-28_2026-03-19` (`valid_from`
2026-02-28, `valid_to` 2026-03-20 exclusive, so 28/02 to 19/03 inclusive). The date comes from the clip folder name
(`YYYYMMDD*...`). A clip of another vehicle, or from a date outside every period, makes T1 stop with
`no extrinsics period covers <date>` and write no clip output. The folder picker in **New run** checks this before accepting the clip.

### Adding a clip

Follow **New run** under [Web](#web). On Linux and macOS the symlink in `data/raw/` points to the original clip folder.
On Windows, adding a clip through the picker requires permission to create directory symlinks. You can also place a
clip directly under `data/raw/`. Then create a run and run the data steps from the web or with the scripts above.

### Training

Training is not on the web. P1.3, P1.4 and P2.6 need a GPU; P1.5 and P2.7 only draw figures from the outputs and need
none (they are not in the web either). On a GPU machine, with the same data root:

```bash
# stage 1 VLM, stage 2 expert, figures
python scripts/phase1.py p1.3 p1.4 p1.5 --run 2026-12-01_full --mode smoke --steps 160
# phase 2 training, figures
python scripts/phase2.py p2.6 p2.7 --run 2026-12-01_full --mode smoke --steps 80
```

Use the same mode for P1.3 and P1.4. P2.6 defaults to the matching model from P1.3. `--init-from` can point to an
`adapter/` for `smoke` or a `checkpoint/` for `full`. Each training step records its mode in `training.json` and in
its `run.yaml` entry.

`--model` sets the base VLM (default `Qwen/Qwen3-VL-8B-Instruct`, downloaded from Hugging Face into
`~/.cache/huggingface`). `--reuse-vlm`, `--reuse-expert`, `--reuse-train` copy in a result trained elsewhere.
Mode `smoke` selects up to 16 evenly spaced samples by default. A legacy pack can still be used if every ID in it
exists in the current sample list. Rerunning P1.1 or P2.5 removes the generated pack. Pass `--pack-ids` to P1.3 or
P2.6 in `smoke` to use exact IDs from a prior run. The sample format and pack layout are in `docs/training_handoff.md`.

## Steps

| Block         | Steps                                                                                                                     |
| ------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `preprocess/` | T1 standard clip, T2 meta-action, T3 cut-in tagger, T3e tagger vs human labels                                            |
| `phase1/`     | P1.1 samples, P1.2 structural checks and one collated example, P1.3 stage 1 VLM, P1.4 stage 2 action expert, P1.5 figures |
| `phase2/`     | P2.1 keyframes, P2.2 CoC by the VLM, P2.3 VLM validation, P2.4 human review, P2.5 samples, P2.6 training, P2.7 figures    |

E1 and E2 (dataset export) close the data pipeline. Splitting into train / val / test is not a data step: P1.3
and P2.6 compute it at training time in mode `full` (`configs/split.yaml`).

The full table (inputs, outputs, files to look at) is `src/tagdrive/pipeline/steps.py`, and the same table is
written to each run's `steps.json` and `README.md`.

Design records (in Vietnamese, under `docs/ai/`; each starts with what changed after it was written):

- `requirements/2026-11-28-feature-refactor.md`: step table, naming, comparison with the outputs the refactor replaced.
- `requirements/2026-12-01-feature-web-ui.md`: first web app (backend still in use).
- `requirements/2026-12-02-feature-web-ui-v2.md`: current web (canvas, node panel, VI/EN), with its plan in `planning/`.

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
- `tagdrive.server`: FastAPI app behind the web (run reports, jobs, review and label saves, export, folder dialogs).
  `web/`: the React frontend; its build is committed in `src/tagdrive/server/static/`.

Sample format and how to load it for training: `docs/training_handoff.md`.

Mentor data and everything derived from it (images, indexes, outputs) stay outside git.
