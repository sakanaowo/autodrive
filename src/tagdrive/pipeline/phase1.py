"""Block `phase1` (học lái): steps P1.1-P1.5 (see `steps.py`)."""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from tagdrive.data.calib import camera_calib_from_period
from tagdrive.fileio import write_atomic
from tagdrive.prep.split import split_prepared_clips
from tagdrive.train.collate import Phase1Collator
from tagdrive.train.constants import PHASE1_LOSS_TOKENS
from tagdrive.train.export import evenly_spaced, export_phase1, read_samples, resolve
from tagdrive.train.tokens import DEFAULT_CONFIG, TrajTokenizer
from tagdrive.train.viz import (conversation_text, draw_answer, draw_input, plot_phase1_loss, plot_phase1_trajectories,
                                tokens_text)

from .preprocess import CONFIGS
from .run import Run, clip_label
from .sample_validation import VALIDATION_FILE, phase1_manifest_stamp, validate_phase1_samples, write_validation
from .steps import MODES, REUSE, RUN

SMOKE_PACK = 16  # samples of the smoke run, evenly spaced over all samples
VLM = "hf/Qwen3-VL-8B-Instruct"  # processor files, relative to VF/data
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"  # weights of the VLM to train (HF id or folder)
# sample drawn in P1.2: clip 03/03 at its cut-in keyframe (also a phase 2 sample, so both phases show the same t0)
SHOW_SAMPLE = ("20260303", 2.0)


def read_ids(path: Path) -> list[str]:
    """Sample ids of a `samples.txt` written by a train run (first word of each line)."""
    return [line.split()[0] for line in path.read_text().splitlines() if line.strip()]


def clear_sample_pack(out: Path) -> None:
    pack = out / "pack"
    if pack.is_symlink():
        pack.unlink()
    elif pack.exists():
        shutil.rmtree(pack)


def p1_1_samples(run: Run, overwrite: bool = False, config: Path = DEFAULT_CONFIG) -> None:
    """Build every valid sample with in-range trajectory tokens and all eight cameras."""
    out = run.prepare("P1.1", overwrite=overwrite)
    shutil.rmtree(out / "arrays", ignore_errors=True)
    clear_sample_pack(out)
    meta = export_phase1([run.step_dir("T1", c) for c in run.clips], out, config_path=config)
    checks = json.loads((out / "checks.json").read_text())
    per_clip = ", ".join(f"{c['num_samples']}" for c in meta["clips"].values())
    error = checks["future_xy_err_max_m"]
    summary = f"P1.1: {meta['num_samples']} mẫu ({per_clip}), bỏ {len(checks['skipped'])} mẫu do token ngoài biên"
    if error is not None:
        summary += f", lệch giải mã tối đa {error['max']} m"
    print(summary)
    note = f"{meta['num_samples']} mẫu, mỗi mẫu 8 camera"
    run.record_step("P1.1", RUN, note=note)


def pick_sample(records: list[dict], clip: str, t0_s: float) -> dict:
    """The record of the clip whose id contains `clip`, at t0 `t0_s`; else the middle record of that clip."""
    mine = [r for r in records if clip in r["clip_id"]]
    if not mine:
        raise ValueError(f"no sample of clip {clip!r}")
    t0 = int(round(t0_s * 1e6))
    hits = [r for r in mine if r["t0_us"] == t0]
    return hits[0] if hits else sorted(mine, key=lambda r: r["t0_us"])[len(mine) // 2]


def default_sample(run: Run, records: list[dict]) -> tuple[str, float]:
    """Sample shown in P1.2 when none is asked for: `SHOW_SAMPLE` if the run has that clip; else the first usable
    P2.1 keyframe of the first clip; else the middle sample of the first clip."""
    if any(c.startswith(SHOW_SAMPLE[0]) for c in run.clips):
        return SHOW_SAMPLE
    clip = run.clips[0]
    kf_path = run.step_dir("P2.1", clip) / "keyframes.json"
    if kf_path.exists():
        ok = [k for k in json.loads(kf_path.read_text()) if k.get("status") == "ok"]
        if ok:
            t_us = ok[0]["t_us"]
            near = min((r for r in records if r["clip_id"] == clip), key=lambda r: abs(r["t0_us"] - t_us),
                       default=None)  # keyframes need not sit on the t0 grid of P1.1
            return clip, (near["t0_us"] if near else t_us) / 1e6
    mine = sorted((r for r in records if r["clip_id"] == clip), key=lambda r: r["t0_us"])
    return clip, (mine[len(mine) // 2]["t0_us"] / 1e6 if mine else SHOW_SAMPLE[1])


def p1_2_conversation(run: Run, overwrite: bool = False, sample: tuple[str, float] | None = None,
                      processor: str | None = None) -> None:
    """One P1.1 sample through the real collate (all cameras): the conversation and token sequence as text,
    the input images and the answer as figures, and a summary of the token counts. `sample` = (clip id or part of
    it, t0 s); default per run."""
    out = run.prepare("P1.2", overwrite=overwrite)
    (out / VALIDATION_FILE).unlink(missing_ok=True)  # Revoke the previous pass before attempting a rerun.
    src = run.step_dir("P1.1")
    stamp = phase1_manifest_stamp(src)
    meta, records = read_samples(src)
    validation = validate_phase1_samples(src, meta, records)
    valid = validation.valid
    if not valid:
        run.record_step("P1.2", RUN, note=f"đã kiểm {len(records)} mẫu, {validation.invalid} mẫu lỗi")
        write_validation(out, stamp, len(records), validation, example_summary=None)
        return
    if sample:
        record = pick_sample(valid, *sample)
    else:
        preferred = default_sample(run, valid)
        record = pick_sample(valid, *preferred) if any(preferred[0] in r["clip_id"] for r in valid) else valid[0]
    collator = Phase1Collator.from_pretrained(src, processor or str(run.data_root / VLM))
    arrays = np.load(src / record["arrays"])
    batch = collator([record])
    checks = json.loads((src / "checks.json").read_text())["per_sample"][record["id"]]
    clip = meta["clips"][record["clip_id"]]
    calib = camera_calib_from_period(
        json.loads((resolve(src, clip["prepared_dir"]) / "calibration.json").read_text()), "CAM_P_F", 0.0)

    t0 = record["t0_us"] / 1e6
    name = f"{clip_label(record['clip_id']).replace('/', '-')}_t0_{t0:.1f}s"
    title = f"phase 1 sample, clip {clip_label(record['clip_id'])}, t0 = {t0:.1f} s"
    msgs = collator.messages(record)
    chat = collator.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    (out / f"{name}_conversation.txt").write_text(conversation_text(record, msgs, chat, run.data_root))
    (out / f"{name}_tokens.txt").write_text(tokens_text(record, batch, collator))
    draw_input(record, arrays, collator, batch, out / f"{name}_input.png", title)
    draw_answer(record, arrays, collator, batch, TrajTokenizer(meta["traj_tokenizer"]), calib, checks,
                out / f"{name}_answer.png", title)
    ids = batch["input_ids"][0]
    n_loss = int((batch["labels"][0] != -100).sum())
    if n_loss != PHASE1_LOSS_TOKENS:
        validation.reject(record, "loss_tokens")
    summary = {"total_tokens": len(ids), "image_tokens": int((ids == collator.processor.image_token_id).sum()),
               "loss_tokens": n_loss}
    summary_path = out / f"{name}_summary.json"
    write_atomic(summary_path, json.dumps(summary) + "\n")
    print(f"P1.2: mẫu {name}: {len(ids)} token, {n_loss} token tính loss")
    run.record_step("P1.2", RUN, note=f"mẫu clip {clip_label(record['clip_id'])}, t0 {t0:.1f} s; "
                    f"{len(ids)} token, {n_loss} token tính loss")
    write_validation(out, stamp, len(records), validation, example_summary=summary_path.name)


def train_set(run: Run, source: str = "P1.1", pack_ids: Path | None = None, *,
              mode: str = "smoke") -> tuple[Path, list[dict]]:
    """Training subset for a phase, with the regional split computed from standard clips."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")
    if mode == "full" and pack_ids is not None:
        raise ValueError("--pack-ids requires --mode smoke")
    src = run.step_dir(source)
    meta, records = read_samples(src)
    if mode == "smoke":
        requested = read_ids(pack_ids) if pack_ids is not None else None
        by_id = {record["id"]: record for record in records}
        legacy = src / "pack"
        if (legacy / "dataset.json").is_file():
            _, packed = read_samples(legacy)
            packed_by_id = {record["id"]: record for record in packed}
            if not packed_by_id.keys() <= by_id.keys():
                print(f"Warning: ignoring {legacy} because it contains IDs absent from {source}", file=sys.stderr)
            elif requested is None:
                return legacy, packed
            elif all(sample_id in packed_by_id for sample_id in requested):
                return legacy, [packed_by_id[sample_id] for sample_id in requested]

        if requested is None:
            return src, evenly_spaced(records, SMOKE_PACK)
        missing = list(dict.fromkeys(sample_id for sample_id in requested if sample_id not in by_id))
        if missing:
            raise ValueError(f"--pack-ids {pack_ids}: sample IDs absent from {source}: {', '.join(missing)}")
        return src, [by_id[sample_id] for sample_id in requested]

    prepared = {clip: resolve(src, info["prepared_dir"]) if "prepared_dir" in info else run.step_dir("T1", clip)
                for clip, info in meta["clips"].items()}
    assignments = split_prepared_clips(prepared, CONFIGS / "split.yaml")["clips"]
    return src, [r for r in records if assignments[r["clip_id"]]["split"] == "train"]


def write_training_mode(out: Path, mode: str) -> None:
    write_atomic(out / "training.json", json.dumps({"mode": mode}) + "\n")


def model_training_mode(run: Run, step_id: str) -> str:
    """Read the recorded mode, or infer it from an unambiguous legacy model directory."""
    mode = run.record["steps"].get(step_id, {}).get("mode")
    if mode in MODES:
        return mode
    out = run.step_dir(step_id)
    adapter, checkpoint = (out / "adapter").is_dir(), (out / "checkpoint").is_dir()
    if adapter == checkpoint:
        return ""
    return "smoke" if adapter else "full"


def reuse_output(run: Run, step_id: str, src: Path, names: list[str], overwrite: bool, note: str, mode: str) -> Path:
    """Copy a train output made elsewhere (another machine, an earlier layout) into the step, never training.
    The run records it as reused, dated by the source's loss.csv."""
    missing = [n for n in names if not (src / n).exists()]
    if missing:
        raise FileNotFoundError(f"{src} lacks {missing}: nothing reused, nothing trained")
    out = run.prepare(step_id, overwrite=overwrite)
    for n in names:
        shutil.rmtree(out / n, ignore_errors=True)
        (shutil.copytree if (src / n).is_dir() else shutil.copy2)(src / n, out / n)
    date = dt.date.fromtimestamp((src / "loss.csv").stat().st_mtime).isoformat()
    write_training_mode(out, mode)
    run.record_step(step_id, REUSE, source=os.path.relpath(src.resolve(), run.data_root.resolve().parent),
                    date=date, note=note, mode=mode)
    return out


def p1_3_train_vlm(run: Run, overwrite: bool = False, reuse: Path | None = None, model_id: str = MODEL_ID,
                   steps: int = 160, processor: str | None = None, pack_ids: Path | None = None,
                   *, mode: str = "smoke") -> None:
    """Stage 1 on the train set (`tagdrive.train.stage1`): QLoRA in mode smoke, full fine-tune in mode full.
    `reuse`: a stage 1 output folder to copy in instead; its samples.txt must list the train set."""
    dataset, records = train_set(run, pack_ids=pack_ids, mode=mode)
    kind = "adapter" if mode == "smoke" else "checkpoint"
    if reuse is not None:
        trained = read_ids(reuse / "samples.txt")
        if trained != [r["id"] for r in records]:
            raise ValueError(f"{reuse}/samples.txt is not the train set of {dataset}")
        reuse_output(run, "P1.3", reuse, ["samples.txt", "loss.csv", kind], overwrite,
                     f"{len(trained)} mẫu, `{kind}/`", mode)
        print(f"P1.3: dùng lại {reuse} ({len(trained)} mẫu, {kind}/)")
        return
    from tagdrive.train.stage1 import train_stage1  # imports torch: kept out of module import (web server)

    out = run.prepare("P1.3", overwrite=overwrite)
    collator = Phase1Collator.from_pretrained(dataset, processor or str(run.data_root / VLM))
    train_stage1(collator, records, out, mode, model_id, steps)
    write_training_mode(out, mode)
    run.record_step("P1.3", RUN, note=f"{len(records)} mẫu, {steps} bước, `{kind}/`", mode=mode)


def p1_4_train_expert(run: Run, overwrite: bool = False, reuse: Path | None = None, model_id: str = MODEL_ID,
                      steps: int = 160, inner: int = 8, processor: str | None = None, *, mode: str = "smoke") -> None:
    """Stage 2 on the samples of P1.3 (`tagdrive.train.stage2`), the VLM frozen; then errors.json from the
    predictions. `reuse`: a stage 2 output folder to copy in instead; its samples.txt must be P1.3's."""
    from tagdrive.train.stage2 import errors, train_stage2  # imports torch: kept out of module import

    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")
    stage1_mode = model_training_mode(run, "P1.3")
    if stage1_mode and stage1_mode != mode:
        raise ValueError(f"P1.3 used mode {stage1_mode}; run P1.4 with --mode {stage1_mode}")
    sample_ids = run.step_dir("P1.3") / "samples.txt"
    ids = read_ids(sample_ids)
    if reuse is not None:
        if read_ids(reuse / "samples.txt") != ids:
            raise ValueError(f"{reuse}/samples.txt differs from the samples of P1.3")
        out = reuse_output(run, "P1.4", reuse, ["samples.txt", "loss.csv", "expert", "predictions.npz"], overwrite,
                           f"{len(ids)} mẫu như P1.3", mode)
    else:
        out = run.prepare("P1.4", overwrite=overwrite)
        dataset, records = train_set(run, pack_ids=sample_ids if mode == "smoke" else None, mode=mode)
        by_id = {r["id"]: r for r in records}
        missing = list(dict.fromkeys(sample_id for sample_id in ids if sample_id not in by_id))
        if missing:
            raise ValueError(f"P1.3 sample IDs absent from the current training set: {', '.join(missing)}")
        collator = Phase1Collator.from_pretrained(dataset, processor or str(run.data_root / VLM))
        kind = "adapter" if mode == "smoke" else "checkpoint"
        train_stage2(collator, [by_id[i] for i in ids], run.step_dir("P1.3") / kind, out, model_id, steps=steps,
                     inner=inner)
        write_training_mode(out, mode)
        run.record_step("P1.4", RUN, note=f"{len(ids)} mẫu như P1.3, {steps} bước × {inner} cập nhật expert", mode=mode)
    pred = np.load(out / "predictions.npz")
    res = {"num_samples": len(ids), "note": "sai số trên mặt đường (m) trên chính các mẫu đã train"}
    for name in ("expert", "vlm"):
        mean, final = errors(pred[f"{name}_xyz"], pred["ego_future_xyz"])
        res[name] = {"mean_m": round(mean, 3), "at_6_4s_m": round(final, 3)}
    res["vlm_token_acc"] = round(float((pred["vlm_tokens"] == pred["future_tokens"]).mean()), 4)
    (out / "errors.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(f"P1.4: expert lệch trung bình {res['expert']['mean_m']} m, VLM {res['vlm']['mean_m']} m")


def p1_5_results(run: Run, overwrite: bool = False) -> None:
    """Loss curves of both stages, and the trained samples' futures from above (real, expert, VLM tokens)."""
    out = run.prepare("P1.5", overwrite=overwrite)
    s1, s2 = run.step_dir("P1.3"), run.step_dir("P1.4")
    plot_phase1_loss(s1 / "loss.csv", s2 / "loss.csv", out / "loss.png")
    mode = model_training_mode(run, "P1.4") or model_training_mode(run, "P1.3")
    plot_phase1_trajectories(s2 / "predictions.npz", out / "trajectories.png", mode)
    print(f"P1.5: {out / 'loss.png'}, {out / 'trajectories.png'}")
    run.record_step("P1.5", RUN)


FUNCS = {"p1.1": p1_1_samples, "p1.2": p1_2_conversation, "p1.3": p1_3_train_vlm, "p1.4": p1_4_train_expert,
         "p1.5": p1_5_results}
