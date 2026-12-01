"""Block `preprocess` (tiền xử lý): steps T1-T4 (see `steps.py`). Each function runs one step for every clip of the run,
writes into the run tree and records the step in run.yaml."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

from tagdrive.data.loaders import image_folder
from tagdrive.evaluate import LABEL_TEMPLATE, EvalResult, evaluate, is_labeled, load_labels
from tagdrive.prep.check import plot_calib, plot_sample
from tagdrive.prep.config import PrepConfig
from tagdrive.prep.convert import convert_clip
from tagdrive.prep.sample import InvalidSample, PreparedClip, ego_10hz
from tagdrive.prep.split import SplitConfig, split_clips
from tagdrive.schema import read_jsonl, write_jsonl
from tagdrive.taggers import CutInTagger
from tagdrive.taggers.meta_action import run_meta_action
from tagdrive.viz import plot_ego, plot_lateral, write_annotated, write_label_video

from .run import Run, clip_label
from .steps import RUN

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
FRONT = "CAM_P_F"  # time axis of meta-action, cut-in and keyframes
CHECK_T0_S = (3.0, 6.0, 10.0)  # samples drawn in T1 checks/
CALIB_T_S = (4.0, 6.0, 8.0)  # LiDAR projections in T1 checks/


def _round(v, nd=3):
    return None if v is None else round(float(v), nd)


# ---- T1 ------------------------------------------------------------------------------------------------------
def t1_standard_clip(run: Run, overwrite: bool = False, config: Path = CONFIGS / "prep.yaml") -> None:
    """Raw clip -> standard clip, then checks/: samples drawn on the image, input frames, LiDAR projection."""
    cfg = PrepConfig.from_yaml(config)
    for clip in run.clips:
        out = run.prepare("T1", clip, overwrite)
        convert_clip(run.raw(clip), out.parent, cfg, overwrite=True)  # `prepare` already refused existing output
        check = out / "checks"
        check.mkdir()
        pc = PreparedClip(out)
        valid = pc.valid_t0s(cameras=[FRONT])
        facts = {
            "valid_t0": {"step_s": 0.1, FRONT: len(valid), "all_cameras": len(pc.valid_t0s()),
                         "range_s": [_round(valid[0] / 1e6, 1), _round(valid[-1] / 1e6, 1)] if len(valid) else None},
            "quality_intervals": len(json.loads((out / "quality.json").read_text())["intervals"]),
            "samples": [],
        }
        for t0 in CHECK_T0_S:
            try:
                plot_sample(pc, int(round(t0 * 1e6)), FRONT, check)
                facts["samples"].append({"t0_s": t0, "ok": True})
            except InvalidSample as e:
                facts["samples"].append({"t0_s": t0, "ok": False, "why": str(e)})
        if (run.raw(clip) / "LIDAR" / "LIDAR_TOP").is_dir():
            _, facts["calib"] = plot_calib(run.raw(clip), CALIB_T_S, check, FRONT)
        else:
            facts["calib"] = "không có LIDAR/LIDAR_TOP: bỏ qua ảnh chiếu LiDAR"
        (check / "checks.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1) + "\n")
        print(f"T1 {clip_label(clip)}: {facts['valid_t0'][FRONT]} t0 hợp lệ ({FRONT}), "
              f"{facts['quality_intervals']} khoảng chất lượng bị đánh dấu")
    run.record_step("T1", RUN)


# ---- T2 ------------------------------------------------------------------------------------------------------
def t2_meta_action(run: Run, overwrite: bool = False) -> None:
    """Ego meta-actions from the 10 Hz egomotion of the standard clip, on the clip time axis."""
    for clip in run.clips:
        out = run.prepare("T2", clip, overwrite)
        ego = ego_10hz(PreparedClip(run.step_dir("T1", clip)), FRONT)
        tags = run_meta_action(ego, clip)
        write_jsonl(tags, out / "tags.jsonl")
        pd.DataFrame({"t": ego.t, "x": ego.x, "y": ego.y, "heading": ego.heading, "speed": ego.speed}).to_csv(
            out / "ego.csv", index=False)
        plot_ego(ego, tags, out / "ego.png")
        print(f"T2 {clip_label(clip)}: {len(tags)} meta-action")
    run.record_step("T2", RUN, note=f"egomotion 10 Hz của T1 trên khoảng {FRONT}, giây theo trục clip chuẩn")


# ---- T3 ------------------------------------------------------------------------------------------------------
def _plain(v):
    """tuples -> lists so the run record stays plain YAML."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def t3_cut_in(run: Run, overwrite: bool = False, config: Path = CONFIGS / "cut_in.yaml", viz: bool = True) -> None:
    """Cut-in tagger (detection + tracking + ego-lane rule in metres); times from the first front frame."""
    tagger = CutInTagger.from_yaml(config)
    recorded = _plain(asdict(tagger.config))
    weights = Path(tagger.config.model)
    if not weights.is_absolute():
        weights = run.data_root / weights
    if not weights.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {weights}")
    tagger.config.model = str(weights)
    for clip in run.clips:
        out = run.prepare("T3", clip, overwrite)
        c = image_folder.load(run.raw(clip), FRONT)
        tracks = tagger.track(c)
        lane = tagger.lane(c, tracks)
        if lane is not None:
            lane.to_csv(out / "lane.csv", index=False)
        tags = tagger.detect(tracks, clip, lane)
        tracks.to_csv(out / "tracks.csv", index=False)
        write_jsonl(tags, out / "tags.jsonl")
        info = {"tagger": tagger.source, "camera": FRONT, "ground_z": float(c.calib.ground_z),
                "ground_z_source": "lidar", "config": recorded}
        (out / "run.yaml").write_text(yaml.safe_dump(info, sort_keys=False, allow_unicode=True))
        if viz:
            plot_lateral(tracks, tags, tagger.config, out / "lateral.png", lane)
            write_annotated(c, tracks, tags, tagger.config, out / "annotated.mp4", lane)
        print(f"T3 {clip_label(clip)}: {tracks['id'].nunique()} xe được track, {len(tags)} tag cut-in")
    run.record_step("T3", RUN)


# ---- T3e -----------------------------------------------------------------------------------------------------
def _tag(g) -> dict:
    return {"start_s": _round(g.start_s), "end_s": _round(g.end_s),
            **{k: g.attributes[k] for k in ("track_id", "cls", "side", "note", "enter_s") if k in g.attributes}}


def _result(r: EvalResult) -> dict:
    return {
        "tp": r.tp, "fp": r.fp, "fn": r.fn, "precision": _round(r.precision), "recall": _round(r.recall),
        "matches": [{"label": _tag(m.label), "pred": _tag(m.pred), "tiou": _round(m.tiou),
                     "d_start": _round(m.d_start), "d_enter": _round(m.d_enter), "d_end": _round(m.d_end)}
                    for m in sorted(r.matches, key=lambda m: m.label.start_s)],
        "false_positives": [_tag(g) for g in r.false_positives],
        "false_negatives": [_tag(g) for g in r.false_negatives],
    }


def t3e_eval(run: Run, overwrite: bool = False, labels_from: Path | None = None, tag: str = "cut_in",
                 min_tiou: float = 0.1, video: bool = True) -> None:
    """Compare T3 tags with human labels in human_labels/<clip>.yaml.

    `labels_from`: a folder of <clip>.yaml label files copied into human_labels/ when a clip has none there yet
    (never over an existing file). A clip with no labels anywhere gets an empty template to fill in."""
    out = run.prepare("T3e", overwrite=overwrite)
    labels_dir = out / "human_labels"
    labels_dir.mkdir(exist_ok=True)
    videos = out / "label_videos"
    copied, templates = [], []
    for clip in run.clips:
        dst = labels_dir / f"{clip}.yaml"
        src = labels_from / f"{clip}.yaml" if labels_from else None
        if not dst.exists() and src is not None and src.is_file():
            shutil.copy2(src, run.guard("T3e", dst))
            copied.append(clip)
        elif not dst.exists():
            run.guard("T3e", dst).write_text(LABEL_TEMPLATE.format(clip_id=clip))
            templates.append(clip)
        if video:
            videos.mkdir(exist_ok=True)
            write_label_video(run.raw(clip) / "CAMERA" / FRONT, videos / f"{clip}.mp4")

    total, per_clip, unlabeled = EvalResult(), {}, []
    for clip in run.clips:
        if not is_labeled(labels_dir / f"{clip}.yaml"):
            n = sum(g.tag == tag for g in read_jsonl(run.step_dir("T3", clip) / "tags.jsonl"))
            per_clip[clip] = {"labeled": False, "preds": n}
            unlabeled.append(clip)
            continue
        labels = [g for g in load_labels(labels_dir / f"{clip}.yaml") if g.tag == tag]
        preds = [g for g in read_jsonl(run.step_dir("T3", clip) / "tags.jsonl") if g.tag == tag]
        r = evaluate(preds, labels, min_tiou)
        per_clip[clip] = {"labels": len(labels), "preds": len(preds), **_result(r)}
        total.matches += r.matches
        total.false_positives += r.false_positives
        total.false_negatives += r.false_negatives
    res = {"tag": tag, "min_tiou": min_tiou, "time_axis": f"giây từ frame {FRONT} đầu tiên", "total": _result(total),
           "clips": per_clip, "unlabeled": unlabeled}
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(f"T3e: TP {total.tp}  FP {total.fp}  FN {total.fn}  "
          f"precision {_round(total.precision)}  recall {_round(total.recall)}"
          + (f"  (chưa gán nhãn, không tính: {len(unlabeled)} clip)" if unlabeled else ""))
    note = []
    if copied:
        note.append(f"nhãn người chép từ `{labels_from}`: {', '.join(clip_label(c) for c in copied)}")
    if templates:
        note.append(f"chưa có nhãn, tạo khung trống: {', '.join(clip_label(c) for c in templates)}")
    run.record_step("T3e", RUN, note="; ".join(note) or None)


# ---- T4 ------------------------------------------------------------------------------------------------------
def t4_split(run: Run, overwrite: bool = False, config: Path = CONFIGS / "split.yaml") -> None:
    """Split by region (mode full only): grid cell of each clip's start point, a whole cell to one split."""
    if not run.in_mode("T4"):
        print(f"T4: bỏ qua (mode {run.mode})")
        return
    out = run.prepare("T4", overwrite=overwrite)
    starts = {}
    for clip in run.clips:
        o = json.loads((run.step_dir("T1", clip) / "meta.json").read_text())["local_origin"]
        starts[clip] = (o["lat"], o["lon"])
    res = split_clips(starts, SplitConfig.from_yaml(config))
    (out / "split.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    counts = {s: sum(v["split"] == s for v in res["clips"].values()) for s in ("train", "val", "test")}
    print(f"T4: {len(res['cells'])} ô, clip theo tập {counts}")
    run.record_step("T4", RUN)


FUNCS = {"t1": t1_standard_clip, "t2": t2_meta_action, "t3": t3_cut_in, "t3e": t3e_eval, "t4": t4_split}
