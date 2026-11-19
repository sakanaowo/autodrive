"""VLM xác nhận một ứng viên cut-in do tracker đưa ra (ý tưởng "người kiểm tra thứ hai").

Câu hỏi ngắn, có/không, trên ảnh CAM_P_F 2 Hz trong cửa sổ [start-1, end+1] của ứng viên.
--box: vẽ box của track nghi vấn lên ảnh (lấy từ outputs/cut_in/<clip>/tracks.csv).
--window: tự đặt cửa sổ (vd đoạn không có cut-in để làm đối chứng).

Ví dụ:
  python experiments/cutin_verify_probe.py ../data/<clip> --track 20 --box
  python experiments/cutin_verify_probe.py ../data/<clip> --window 12 18
"""

from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from tagdrive.data.frames import FrameSource
from tagdrive.schema import read_jsonl

PROMPT = """These {n} images are consecutive front-camera frames from a car (the ego vehicle), {step:g} s apart, from t={a:.1f}s to t={b:.1f}s.
{box_note}
Question: during this time, does another car, bus or truck move INTO the ego vehicle's lane in front of the ego vehicle, coming from the side (an adjacent lane or a side road)? A vehicle that was already in the ego lane the whole time does not count.
Answer in JSON: cut_in (true/false), from_side ("left", "right" or "none"), vehicle (short description), enter_time_s (time it enters the ego lane, or null), reason (one sentence)."""
BOX_NOTE = "A green box marks the vehicle to check."
SCHEMA = {
    "type": "object",
    "properties": {
        "cut_in": {"type": "boolean"},
        "from_side": {"type": "string", "enum": ["left", "right", "none"]},
        "vehicle": {"type": "string"},
        "enter_time_s": {"type": ["number", "null"]},
        "reason": {"type": "string"},
    },
    "required": ["cut_in", "from_side", "vehicle", "enter_time_s", "reason"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir", type=Path)
    ap.add_argument("--track", type=int, help="track id của ứng viên trong tags.jsonl")
    ap.add_argument("--window", type=float, nargs=2, help="cửa sổ tự đặt (giây)")
    ap.add_argument("--box", action="store_true")
    ap.add_argument("--pred", type=Path, default=Path("outputs/cut_in"))
    ap.add_argument("--model", default="qwen3-vl:8b-instruct")
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--out", type=Path, default=Path("experiments/outputs/cutin_verify"))
    args = ap.parse_args()

    clip_id = args.clip_dir.name
    tracks = pd.read_csv(args.pred / clip_id / "tracks.csv")
    if args.window:
        a, b = args.window
    else:
        tag = next(g for g in read_jsonl(args.pred / clip_id / "tags.jsonl") if g.attributes["track_id"] == args.track)
        a, b = max(0.0, tag.start_s - 1), tag.end_s + 1
    front = FrameSource(args.clip_dir / "CAMERA" / "CAM_P_F")
    tr = tracks[tracks.id == args.track] if args.track is not None else tracks.iloc[:0]

    images, times = [], []
    for t in np.arange(a, b + 1e-6, args.step):
        ts, img = front.nearest(t)
        if args.box and len(tr):
            r = tr.iloc[(tr.t - ts).abs().argmin()]
            if abs(r.t - ts) < 0.05:
                cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (0, 255, 0), 6)
        cv2.putText(img, f"t={ts:.1f}s", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 255, 255), 6)
        h = int(round(img.shape[0] * args.width / img.shape[1]))
        img = cv2.resize(img, (args.width, h), interpolation=cv2.INTER_AREA)
        images.append(base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode())
        times.append(round(ts, 2))

    prompt = PROMPT.format(n=len(images), step=args.step, a=a, b=b, box_note=BOX_NOTE if args.box else "")
    body = {
        "model": args.model, "stream": False, "format": SCHEMA,
        "options": {"temperature": 0, "num_ctx": 32768},
        "messages": [{"role": "user", "content": prompt, "images": images}],
    }
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            resp = json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"ollama {e.code}: {e.read().decode()[:500]}")
    result = {
        "answer": json.loads(resp["message"]["content"]),
        "model": args.model, "window_s": [a, b], "box": args.box, "track": args.track,
        "frame_times_s": times, "seconds": round(time.time() - t0, 1), "prompt_tokens": resp.get("prompt_eval_count"),
    }
    print(json.dumps({k: result[k] for k in ("window_s", "box", "answer", "seconds")}, ensure_ascii=False))
    out = args.out / clip_id
    out.mkdir(parents=True, exist_ok=True)
    name = f"{a:g}-{b:g}_{'box' if args.box else 'plain'}_{args.model.replace(':', '_')}.json"
    (out / name).write_text(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
