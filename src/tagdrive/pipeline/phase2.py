"""Block `phase2` (học giải thích): steps P2.1-P2.7 (see `steps.py`).

P2.2 and P2.3 call a paid API: they run only with `api=True`, or copy an earlier CoC run in with `reuse`. P2.4 is a
person's file: code writes its empty skeleton once and never touches it again.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from tagdrive.coc.config import CocConfig
from tagdrive.coc.keyframes import Keyframe, select_keyframes
from tagdrive.coc.openai_client import DEFAULT_ENV_FILE, ResponsesClient, load_env_file
from tagdrive.coc.pipeline import estimate_clip, label_clip, record_run, validate_clip
from tagdrive.coc.review import labels_of, load_review, unreviewed, write_review_skeleton
from tagdrive.coc.validate import STAGES
from tagdrive.prep.sample import PreparedClip
from tagdrive.schema import read_jsonl
from tagdrive.train.collate import Phase1Collator
from tagdrive.train.export import pack_phase1, read_samples
from tagdrive.train.phase2 import export_phase2
from tagdrive.train.tokens import DEFAULT_CONFIG
from tagdrive.train.viz import plot_phase2_answers, plot_phase2_loss
from tagdrive.viz import plot_keyframes

from .phase1 import MODEL_ID, VLM, read_ids, reuse_output
from .preprocess import CONFIGS, FRONT
from .run import Run, clip_label
from .steps import REUSE, RUN

NO_API = ("{step} calls a paid API (OpenAI): pass api=True (--api), or reuse=<an earlier CoC run folder> "
          "(--reuse-coc) to copy its results in")


def _config(config: Path) -> CocConfig:
    cfg = CocConfig.from_yaml(config)
    if cfg.camera != FRONT:
        raise ValueError(f"{config}: camera {cfg.camera}, but meta-action (T2) and cut-in (T3) use {FRONT}")
    return cfg


def _date(mtime: float) -> str:
    return dt.date.fromtimestamp(mtime).isoformat()


def _rel(run: Run, path: Path) -> str:
    return os.path.relpath(Path(path).resolve(), run.data_root.resolve().parent)


def keyframes_of(run: Run, clip: str) -> list[Keyframe]:
    data = json.loads((run.step_dir("P2.1", clip) / "keyframes.json").read_text())
    return [Keyframe.from_dict(d) for d in data]


def keyframes_hash(run: Run) -> str:
    """sha256 of the P2.1 keyframes.json bytes of every clip, in run order: changes when the keyframes change."""
    h = hashlib.sha256()
    for clip in run.clips:
        path = run.step_dir("P2.1", clip) / "keyframes.json"
        if not path.exists():
            raise FileNotFoundError(f"P2.1 keyframes of clip {clip} missing: {path}")
        h.update(path.read_bytes())
    return h.hexdigest()


# ---- P2.1 ----------------------------------------------------------------------------------------------------
def p2_1_keyframes(run: Run, overwrite: bool = False, config: Path = CONFIGS / "coc.yaml") -> None:
    """Keyframes from the meta-actions of T2 and the cut-in tags of T3 (no meta-action computed again)."""
    cfg = _config(config)
    total = 0
    for clip in run.clips:
        out = run.prepare("P2.1", clip, overwrite)
        pc = PreparedClip(run.step_dir("T1", clip))
        meta = read_jsonl(run.step_dir("T2", clip) / "tags.jsonl")
        cut_in = read_jsonl(run.step_dir("T3", clip) / "tags.jsonl")
        sel = select_keyframes(pc, cut_in, cfg, meta)
        (out / "keyframes.json").write_text(
            json.dumps([k.as_dict() for k in sel.keyframes], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        plot_keyframes(sel, int(pc.frame_t[cfg.camera][0]), f"clip {clip_label(clip)}", out / "keyframes.png")
        ok = [k.t_us / 1e6 for k in sel.keyframes if k.ok]
        total += len(ok)
        print(f"P2.1 {clip_label(clip)}: keyframe {', '.join(f'{t:.2f}' for t in ok)} s")
    run.record_step("P2.1", RUN, note=f"{total} keyframe dùng được")


# ---- P2.2 ----------------------------------------------------------------------------------------------------
def _usage_rows(path: Path, steps: set[str]) -> str:
    if not path.exists():
        return ""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return "".join(line + "\n" for line in lines if json.loads(line)["step"] in steps)


def p2_2_coc_vlm(run: Run, overwrite: bool = False, reuse: Path | None = None, api: bool = False,
                 config: Path = CONFIGS / "coc.yaml", estimate: bool = False,
                 estimate_json: Path | None = None) -> None:
    """A CoC label per usable keyframe. `reuse`: copy `<reuse>/<clip>/cot_*.yaml` and the labeling rows of its
    usage.jsonl; every keyframe of P2.1 must have its label there. `estimate`: print the cost, write nothing.
    `estimate_json` (implies `estimate`): also write the rows, total and keyframes hash there."""
    cfg = _config(config)
    if estimate or estimate_json is not None:
        kf_hash = keyframes_hash(run) if estimate_json is not None else None  # before the rows: a later P2.1 change shows
        rows = []
        for clip in run.clips:
            pc = PreparedClip(run.step_dir("T1", clip))
            est = estimate_clip(pc, keyframes_of(run, clip), read_jsonl(run.step_dir("T2", clip) / "tags.jsonl"), cfg)
            cost = sum(e["cost_usd"] or 0 for e in est)
            print(f"P2.2 + P2.3 {clip_label(clip)}: {len(est)} keyframe, ước tính ~${cost:.2f}")
            rows += [{"clip_id": clip, **e} for e in est]
        if estimate_json is not None:
            costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
            doc = {"run_id": run.run_id, "keyframes_hash": kf_hash, "rows": rows,
                   "total_usd": sum(costs) if costs else None}
            estimate_json.parent.mkdir(parents=True, exist_ok=True)
            estimate_json.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return
    if reuse is None and not api:
        raise RuntimeError(NO_API.format(step="P2.2"))
    out = run.prepare("P2.2", overwrite=overwrite)
    if reuse is not None:
        n = 0
        for clip in run.clips:
            wanted = {k.t_us for k in keyframes_of(run, clip) if k.ok}
            have = {int(p.stem.split("_")[1]): p for p in (reuse / clip).glob("cot_*.yaml")}
            if set(have) != wanted:
                raise ValueError(f"{reuse / clip}: labels at {sorted(have)}, keyframes of P2.1 at {sorted(wanted)}")
            (out / clip).mkdir(exist_ok=True)
            for p in have.values():
                shutil.copy2(p, out / clip / p.name)
            n += len(have)
        (out / "usage.jsonl").write_text(_usage_rows(reuse / "usage.jsonl", {"coc"}), encoding="utf-8")
        if (reuse / "run.yaml").exists():
            shutil.copy2(reuse / "run.yaml", out / "run.yaml")
        date = max(p.stat().st_mtime for p in reuse.glob("*/cot_*.yaml"))
        run.record_step("P2.2", REUSE, source=_rel(run, reuse), date=_date(date),
                        note=f"{n} câu CoC, khớp keyframe của P2.1")
        print(f"P2.2: dùng lại {n} câu CoC từ {reuse}")
        return
    load_env_file(DEFAULT_ENV_FILE)
    client = ResponsesClient.from_config(cfg)
    cost = 0.0
    for clip in run.clips:
        pc = PreparedClip(run.step_dir("T1", clip))
        s = label_clip(pc, keyframes_of(run, clip), read_jsonl(run.step_dir("T2", clip) / "tags.jsonl"), client,
                       cfg, out)
        record_run(out / "run.yaml", cfg, client, s, "P2.2")
        cost += s.cost_usd
        print(f"P2.2 {clip_label(clip)}: viết {s.labeled}, dùng lại {s.reused}, lỗi {s.errors}, ${s.cost_usd:.3f}")
    run.record_step("P2.2", RUN, note=f"API {cfg.model}, ${cost:.2f}")


# ---- P2.3 ----------------------------------------------------------------------------------------------------
def p2_3_vlm_validation(run: Run, overwrite: bool = False, reuse: Path | None = None, api: bool = False,
                        config: Path = CONFIGS / "coc.yaml") -> None:
    """The 3 validation stages per label of P2.2. `reuse`: copy the stage files of an earlier CoC run and the
    validation rows of its usage.jsonl; every label of P2.2 must have an ok row in every stage."""
    cfg = _config(config)
    if reuse is None and not api:
        raise RuntimeError(NO_API.format(step="P2.3"))
    out = run.prepare("P2.3", overwrite=overwrite)
    labels = run.step_dir("P2.2")
    keys = {f"{c}_{t}" for c, t, *_ in labels_of(labels)}
    if reuse is not None:
        for spec in STAGES.values():
            rows = json.loads((reuse / f"{spec['output']}.json").read_text())
            ok = {r["row_key"] for r in rows if r.get("ok")}
            if not keys <= ok:
                raise ValueError(f"{reuse / spec['output']}.json lacks ok rows for {sorted(keys - ok)}")
            for ext in (".json", ".jsonl"):
                shutil.copy2(reuse / f"{spec['output']}{ext}", out / f"{spec['output']}{ext}")
        (out / "usage.jsonl").write_text(_usage_rows(reuse / "usage.jsonl", {"stage1", "stage2", "stage3"}),
                                         encoding="utf-8")
        date = max((reuse / f"{s['output']}.jsonl").stat().st_mtime for s in STAGES.values())
        run.record_step("P2.3", REUSE, source=_rel(run, reuse), date=_date(date),
                        note=f"{len(keys)} câu × 3 lượt, đủ cho mọi câu của P2.2")
        print(f"P2.3: dùng lại 3 lượt kiểm tra của {len(keys)} câu từ {reuse}")
        return
    load_env_file(DEFAULT_ENV_FILE)
    client = ResponsesClient.from_config(cfg)
    cost = 0.0
    for clip in run.clips:
        s = validate_clip(PreparedClip(run.step_dir("T1", clip)), labels, client, cfg, out)
        record_run(out / "run.yaml", cfg, client, s, "P2.3")
        cost += s.cost_usd
    run.record_step("P2.3", RUN, note=f"API {cfg.model}, ${cost:.2f}")


# ---- P2.4 ----------------------------------------------------------------------------------------------------
def review_count_clause(review: dict, labels: list[tuple]) -> str:
    """`x/y câu đã duyệt (ok n, wrong n)`: how many labels have a verdict, split by verdict."""
    missing = unreviewed(review, labels)
    verdicts = [e.get("verdict") for e in review["labels"] if e.get("verdict")]
    summary = ", ".join(f"{v} {verdicts.count(v)}" for v in ("ok", "wrong", "unsure") if v in verdicts)
    return f"{len(labels) - len(missing)}/{len(labels)} câu đã duyệt ({summary or 'chưa có'})"


_COUNT_CLAUSE = re.compile(r"\d+/\d+ câu đã duyệt \([^)]*\)")
_WEB_SUFFIX = re.compile(r"; sửa trên web \d{4}-\d{2}-\d{2}")


def refresh_review_note(run: Run) -> str:
    """Recompute the count clause of P2.4's note in run.yaml after a review edit on the web, and mark the date.
    Keeps the rest of the record (how, source, date); records a new RUN step if P2.4 has none. Returns the note."""
    clause = review_count_clause(load_review(run.step_dir("P2.4") / "review.yaml"), labels_of(run.step_dir("P2.2")))
    today = dt.date.today().isoformat()
    rec = (run.record.get("steps") or {}).get("P2.4")
    if rec is None:
        note = f"{clause}; sửa trên web {today}"
        run.record_step("P2.4", RUN, note=note)
        return note
    old = _WEB_SUFFIX.sub("", rec.get("note") or "")
    note = _COUNT_CLAUSE.sub(clause, old) if _COUNT_CLAUSE.search(old) else (f"{old}; {clause}" if old else clause)
    note += f"; sửa trên web {today}"
    # keep how / source / date as recorded; only the note changes
    run.record_step("P2.4", rec["how"], source=rec.get("source"), date=rec.get("date"), note=note)
    return note


def p2_4_human_review(run: Run, overwrite: bool = False, reuse: Path | None = None) -> None:
    """review.yaml, written by a person. An existing one is never touched; else copy `<reuse>/review.yaml`, else
    write the empty skeleton listing the labels of P2.2. Reports labels still without a verdict."""
    out = run.prepare("P2.4", overwrite=overwrite)
    path = out / "review.yaml"
    labels = labels_of(run.step_dir("P2.2"))
    how, source, note = RUN, None, ""
    if path.exists():
        note = "review.yaml có sẵn, không ghi đè"
    elif reuse is not None:
        shutil.copy2(reuse / "review.yaml", run.guard("P2.4", path))
        how, source, note = REUSE, _rel(run, reuse / "review.yaml"), "chép nhận xét của người"
    else:
        write_review_skeleton(run.step_dir("P2.2"), run.guard("P2.4", path))
        note = "tạo khung trống để người duyệt"
    review = load_review(path)
    missing = unreviewed(review, labels)
    note += "; " + review_count_clause(review, labels)
    print(f"P2.4: {note}")
    for c, t in missing:
        print(f"  chưa duyệt: {clip_label(c)} {t / 1e6:.2f} s")
    if how == REUSE:
        run.record_step("P2.4", REUSE, source=source, date=_date((reuse / "review.yaml").stat().st_mtime), note=note)
    else:
        run.record_step("P2.4", RUN, note=note)


# ---- P2.5 ----------------------------------------------------------------------------------------------------
def p2_5_samples(run: Run, overwrite: bool = False, config: Path = DEFAULT_CONFIG, pack_ids: Path | None = None) -> None:
    """One sample per usable label of P2.2 as judged in P2.4 (a person's sentence first, else the VLM's when ok).
    Mode smoke: `pack/` of every sample, or exactly the ids of `pack_ids` (samples.txt of a reused train run).
    Mode full: the clip splits of T4 in dataset.json."""
    out = run.prepare("P2.5", overwrite=overwrite)
    for sub in ("arrays", "pack"):
        shutil.rmtree(out / sub, ignore_errors=True)
    splits = None
    if run.mode == "full":
        split = json.loads((run.step_dir("T4") / "split.json").read_text())
        splits = {c: v["split"] for c, v in split["clips"].items()}
    meta = export_phase2(run.step_dir("P2.2"), run.step_dir("P2.4") / "review.yaml",
                         [run.step_dir("T1", c) for c in run.clips], out, config_path=config, splits=splits)
    sources = [u["cot_source"] for u in meta["used"]]
    note = (f"{meta['num_samples']} mẫu ({sources.count('vlm')} câu VLM được duyệt ok, "
            f"{sources.count('human_corrected')} câu người sửa), bỏ {len(meta['skipped'])} câu")
    if run.mode == "smoke":
        _, records = read_samples(out)
        ids = read_ids(pack_ids) if pack_ids is not None else [r["id"] for r in records]
        packed = pack_phase1(out, out / "pack", ids)
        how = f"đúng các mẫu đã train, id lấy từ `{pack_ids}`" if pack_ids is not None else "mọi mẫu"
        note += f"; pack/ gồm {packed['num_samples']} mẫu, {how}"
    print(f"P2.5: {note}")
    run.record_step("P2.5", RUN, note=note)


# ---- P2.6, P2.7 ----------------------------------------------------------------------------------------------
def p2_6_train(run: Run, overwrite: bool = False, reuse: Path | None = None, init_from: Path | None = None,
               model_id: str = MODEL_ID, steps: int = 80, processor: str | None = None) -> None:
    """Phase 2 training from the phase 1 model (`init_from`, default P1.3 of the run: `adapter/` in mode smoke,
    `checkpoint/` in mode full). Trains on the pack (smoke) or the train split (full). `reuse`: a phase 2 train
    output folder to copy in instead; its samples.txt must be the samples of P2.5 it was trained on."""
    src = run.step_dir("P2.5")
    if run.mode == "smoke":
        dataset, records = src / "pack", read_samples(src / "pack")[1]
    else:
        meta, all_records = read_samples(src)
        dataset, records = src, [r for r in all_records if meta["clips"][r["clip_id"]]["split"] == "train"]
    from tagdrive.train.phase2_train import KIND, train_phase2  # imports torch: kept out of module import

    kind = KIND[run.mode]
    _, every = read_samples(src)
    if reuse is not None:
        trained = read_ids(reuse / "samples.txt")
        if trained != [r["id"] for r in records]:
            raise ValueError(f"{reuse}/samples.txt is not the train set of {dataset}")
        note = f"{len(trained)} mẫu, `{kind}/`"
        if len(every) != len(trained):
            note += f"; P2.5 nay có {len(every)} mẫu, {len(every) - len(trained)} mẫu chưa được train"
        reuse_output(run, "P2.6", reuse, ["samples.txt", "loss.csv", kind, "generations.json", "predictions.npz"],
                     overwrite, note)
        print(f"P2.6: dùng lại {reuse} ({note})")
        return
    out = run.prepare("P2.6", overwrite=overwrite)
    init = init_from or run.step_dir("P1.3") / kind
    collator = Phase1Collator.from_pretrained(dataset, processor or str(run.data_root / VLM))
    res = train_phase2(collator, records, init, out, run.mode, model_id, steps=steps)
    run.record_step("P2.6", RUN, note=f"{len(records)} mẫu, {steps} bước, từ `{_rel(run, init)}`; câu đúng "
                    f"nguyên văn {res['identical_sentences']}/{len(records)}")


def p2_7_results(run: Run, overwrite: bool = False) -> None:
    """Loss of both parts, and per trained sample the sentence and future before / after phase 2."""
    out = run.prepare("P2.7", overwrite=overwrite)
    s = run.step_dir("P2.6")
    plot_phase2_loss(s / "loss.csv", out / "loss.png")
    plot_phase2_answers(s / "predictions.npz", s / "generations.json", out / "answers.png", run.mode)
    print(f"P2.7: {out / 'loss.png'}, {out / 'answers.png'}")
    run.record_step("P2.7", RUN)


FUNCS = {"p2.1": p2_1_keyframes, "p2.2": p2_2_coc_vlm, "p2.3": p2_3_vlm_validation, "p2.4": p2_4_human_review,
         "p2.5": p2_5_samples, "p2.6": p2_6_train, "p2.7": p2_7_results}
