"""Bước 3 của alpamayo-coc-autolabeler (VLM viết CoC) trên clip VF thật, có egomotion.

Khác `coc_prompt_probe.py` (2026-11-07, video không có egomotion):
- Ảnh gốc CAM_P_F (không nén lại), lấy theo timestamp thật.
- Meta-action thật (tagdrive.taggers.meta_action trên NAV), mỗi ảnh một dòng như
  `MetaActionLoader.process_meta_action` (add_ts_prefix). Lane: "Not Available" (không có HD map).
- Tốc độ ego dọc/ngang theo format `VectorLoader.convert_speed_to_text` (ngang: dương = sang phải).
- Prompt nguyên văn `coc_labeling/prompts/vlm/coc.py`, thứ tự 8 tin nhắn như
  `CoCAgent._build_input_message_with_prompt`. Cửa sổ mặc định của repo: 2 s quá khứ + 6 s tương lai, 2 Hz.
- Gọi model local qua ollama (không gửi data ra ngoài).

Ví dụ:
  python experiments/coc_vf_probe.py ../data/<clip> --keyframe 5.7
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from tagdrive.data.loaders import image_folder
from tagdrive.taggers.meta_action import run_meta_action

REPO_SRC = Path(__file__).resolve().parents[2] / "alpamayo-coc-autolabeler" / "src"
sys.path.insert(0, str(REPO_SRC))
from coc_labeling.prompts.vlm import coc as P  # noqa: E402

HIST_S, FUT_S, STEP_S = 2.0, 6.0, 0.5  # config/data_loader/default.yaml
DISPLAY = {  # meta_action_loader._ACTION_DISPLAY_TEXT
    "gentle_acceleration": "Gentle Acceleration", "strong_acceleration": "Strong Acceleration",
    "gentle_deceleration": "Gentle Deceleration", "strong_deceleration": "Strong Deceleration",
    "maintain_speed": "Maintain Speed", "stop": "Stop", "reverse": "Reverse",
    "steer_right": "Steer Right", "steer_left": "Steer Left", "sharp_steer_right": "Sharp Steer Right",
    "sharp_steer_left": "Sharp Steer Left", "go_straight": "Go Straight",
    "reverse_right": "Reverse Right", "reverse_left": "Reverse Left",
}
SCHEMA = {  # prompts/common.py OutputSchema
    "type": "object",
    "properties": {
        "ego_behavior_schema": {
            "type": "object",
            "properties": {"effect_on_ego_behavior": {"type": "string"}},
            "required": ["effect_on_ego_behavior"],
        }
    },
    "required": ["ego_behavior_schema"],
}


def action_at(tags, prefix, t):
    for g in tags:
        if g.tag.startswith(prefix) and g.start_s <= t < g.end_s + 1e-6:
            return DISPLAY.get(g.tag.split(".")[-1], "Not Available")
    return "Not Available"


def meta_action_text(tags, kf, rel):
    lines = [
        f"(t={r:+.1f}s) longitudinal: {action_at(tags, 'ego.long.', kf + r)}, "
        f"lateral: {action_at(tags, 'ego.lat.', kf + r)}, lane: Not Available"
        for r in rel
    ]
    return "\nMeta-actions by sampled timestamp (relative to event, unit: seconds):\n" + "\n".join(lines)


def ego_speed_text(ego, kf, rel):
    vx, vy = np.gradient(ego.x, ego.t), np.gradient(ego.y, ego.t)
    c, s = np.cos(ego.heading), np.sin(ego.heading)
    v_long = vx * c + vy * s
    v_right = -(-vx * s + vy * c)  # heading frame: left = +; repo: rightward = +
    tt = kf + rel
    lo, la = np.interp(tt, ego.t, v_long), np.interp(tt, ego.t, v_right)
    fmt = lambda v, n: "[" + ", ".join(f"(t={r:.1f}s, {n}={x:.3f} m/s)" for r, x in zip(rel, v)) + "]"  # noqa: E731
    return (
        "Ego speed time series (relative to event time t=0.0s):\n"
        f"- Longitudinal (m/s): {fmt(lo, 'v_long')}\n"
        f"- Lateral (m/s): {fmt(la, 'v_lat')}\n"
        "Positive lateral speed means rightward motion, negative means leftward motion."
    )


def frames_b64(front, kf, rel, width):
    out, used = [], []
    for r in rel:
        t, img = front.nearest(kf + r)
        h = int(round(img.shape[0] * width / img.shape[1]))
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        out.append(base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode())
        used.append(round(t, 2))
    return out, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir", type=Path)
    ap.add_argument("--keyframe", type=float, required=True, help="giây từ frame đầu (mốc t=0 của prompt)")
    ap.add_argument("--model", default="qwen3-vl:8b")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--num-ctx", type=int, default=32768)
    ap.add_argument("--out", type=Path, default=Path("experiments/outputs/coc_vf"))
    args = ap.parse_args()

    clip = image_folder.load(args.clip_dir, ground_z=0.0)  # ground_z không dùng ở đây
    tags = run_meta_action(clip.ego, clip.clip_id)
    rel = np.arange(-HIST_S, FUT_S, STEP_S)  # -2.0 .. +5.5, 16 ảnh như repo
    images, used = frames_b64(clip.front, args.keyframe, rel, args.width)
    ma, ego_txt = meta_action_text(tags, args.keyframe, rel), ego_speed_text(clip.ego, args.keyframe, rel)
    messages = [
        {"role": "system", "content": P.system},
        {"role": "user", "content": P.images_prompt},
        {"role": "user", "content": "", "images": images},
        {"role": "user", "content": P.meta_action_prompt},
        {"role": "user", "content": ma},
        {"role": "user", "content": P.ego_state_prompt},
        {"role": "user", "content": ego_txt},
        {"role": "user", "content": P.output_prompts},
    ]
    body = {
        "model": args.model, "stream": False, "format": SCHEMA, "think": False,
        "options": {"temperature": 0, "num_ctx": args.num_ctx}, "messages": messages,
    }
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.load(r)
    content = resp["message"].get("content", "")
    try:
        answer = json.loads(content)
    except json.JSONDecodeError:
        answer = {"raw": content, "thinking": resp["message"].get("thinking", "")[-2000:],
                  "done_reason": resp.get("done_reason")}
    result = {
        "answer": answer,
        "model": args.model, "keyframe_s": args.keyframe, "frame_times_s": used,
        "seconds": round(time.time() - t0, 1), "prompt_tokens": resp.get("prompt_eval_count"),
        "meta_action_text": ma, "ego_text": ego_txt,
    }
    print(json.dumps({k: result[k] for k in ("answer", "seconds", "prompt_tokens")}, indent=2, ensure_ascii=False))
    out = args.out / clip.clip_id
    out.mkdir(parents=True, exist_ok=True)
    (out / f"coc_{args.model.replace(':', '_')}_kf{args.keyframe}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
