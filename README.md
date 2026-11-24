# tagdrive

Video-based tagging and data preparation for autonomous-driving data mining (VinUni internship project).

## Setup

```bash
conda activate tagdrive
pip install -e ".[dev,lidar,prep,coc]"   # + [track] for detection/tracking (ultralytics, AGPL-3.0)
```

## Train samples from a raw VF clip (`tagdrive.prep`)

Converts a raw clip into an Alpamayo-style clip (frame index per camera, egomotion, calibration, quality report), then cuts train samples at any t0 when read.
Images stay as the raw JPGs: the index records each frame's real time and file name, and `meta.json` records `source_dir`. If the raw clip moves, re-run the converter (0.1 s per clip).

```bash
python scripts/prep_clip.py <raw_clip_dir> --out ../data/processed
python scripts/check_sample.py ../data/processed/<clip_id> --t0 3.0 5.7 10.0   # images in <clip>/checks/
```

```python
from tagdrive.prep.sample import PreparedClip

clip = PreparedClip("../data/processed/<clip_id>")
t0s = clip.valid_t0s(cameras=["CAM_P_F"])          # clip microseconds, 0 = first camera frame
s = clip.sample(int(t0s[0]), cameras=["CAM_P_F"])
s["image_frames"]    # (cameras, 4, 3, H, W) uint8, at t0 - 0.3 ... t0
s["ego_history_xyz"] # (16, 3) past 1.5 s, vehicle frame at t0 (x forward, y left, z up)
s["ego_future_xyz"]  # (64, 3) next 6.4 s: the training target
```

Sample keys follow `load_physical_aiavdataset` of NVlabs/alpamayo2. Design, decisions and measurements: `docs/ai/*/2026-11-11-feature-vf-dataset-prep.md`.

## CoC labels and explained-driving samples (`tagdrive.coc`)

Alpamayo CoC auto-labeling (keyframes from meta-action and cut-in tags, VLM label, 3 VLM validation stages) on a prepared clip, through the OpenAI Responses API, then raw C samples (B sample at t0 = keyframe + CoC + 64x2 acceleration/curvature). Needs `pip install -e ".[coc]"`, `alpamayo2_super` (`pip install -e ../alpamayo2`), and `OPENAI_API_KEY` (exported or in the git-ignored `.env`).

```bash
python scripts/run_coc_pipeline.py ../data/processed/<clip> [...] --out ../data/coc/<run> --dry-run   # keyframes + cost, no API
python scripts/run_coc_pipeline.py ../data/processed/<clip> --out ../data/coc/<run> --only 2.0        # one keyframe
python scripts/run_coc_pipeline.py ../data/processed/<clip> [...] --out ../data/coc/<run>             # all; re-runs never pay twice
python scripts/run_coc_pipeline.py --out ../data/coc/<run> --init-review                               # review.yaml for a person
python scripts/run_coc_pipeline.py ../data/processed/<clip> [...] --out ../data/coc/<run> --offline   # push review.yaml into samples, no API
```

Cut-in tags come from `outputs/cut_in/<clip_id>/tags.jsonl` (`scripts/run_cut_in.py`). Prompts (copied, editable): `src/tagdrive/coc/prompts/`. Sample format and what the training side still has to do: `docs/training_handoff.md`. Design and results: `docs/ai/*/2026-11-18-feature-vf-coc-pipeline.md`.

## Web UI (`tagdrive.server` + `web/`)

Local web app that draws the real data of every pipeline step on one clip (raw sensors, standard clip, A → B driving samples, A → C keyframes / VLM labels / validation, B → C samples), lets a person review each CoC label (writes `<run>/review.yaml`), rebuilds the C samples offline, and shows a results page per run (verdicts, API cost, VLM self-scores against verdicts, VLM / cut-in tracker disagreements). Never calls OpenAI; listens on 127.0.0.1 only.

```bash
pip install -e ".[ui,prep,coc]"
cd web && npm ci && npm run build && cd ..   # once, and after changing web/src
python scripts/serve_ui.py                   # http://127.0.0.1:8000, data paths in configs/ui.yaml
```

Frontend development: `npm run dev` in `web/` (http://127.0.0.1:5173, `/api` proxied to port 8000). Restart `serve_ui.py` after changing Python code. Design, decisions and test results: `docs/ai/*/2026-11-19-feature-review-ui.md`.

## Taggers

- `scripts/run_cut_in.py`: cut-in tags from one camera (detection + tracking + rules in metres).
- `scripts/run_meta_action.py`: ego meta-actions from the NAV log (Alpamayo CoC auto-labeler step 1).
- `scripts/eval_tags.py`: compare tags with human labels (temporal IoU).

Mentor data and everything derived from it (images, indexes, outputs) stay outside git.
