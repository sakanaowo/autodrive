"""Thử nhanh: VLM local (ollama) có phát hiện được cut-in từ video dashcam không.

Hai chế độ:
  single : hỏi từng frame riêng lẻ (giống tagger frame-based)
  multi  : đưa nhiều frame liên tiếp vào MỘT câu hỏi (xấp xỉ "xem video")

Chỉ dùng thư viện chuẩn + ffmpeg + ollama đang chạy ở localhost:11434.

Ví dụ:
  python cutin_probe.py ../../temp/sample_data_1.mp4 --mode multi
  python cutin_probe.py ../../temp/sample_data_1.mp4 --mode single
  python cutin_probe.py ../../temp/sample_data_1.mp4 --mode multi --start 4 --end 6
"""

import argparse
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/chat"

CUTIN_DEFINITION = (
    "Definition: a CUT-IN happens when another four-wheeled vehicle (car, SUV, van, "
    "truck, bus) moves into the ego vehicle's lane from an adjacent lane, a side road "
    "or a driveway, and ends up directly in front of the ego vehicle. Motorbikes and "
    "bicycles do not count. A vehicle that was already driving ahead in the ego lane "
    "the whole time is NOT a cut-in."
)

MULTI_SCHEMA = {
    "type": "object",
    "properties": {
        "cut_in": {"type": "boolean"},
        "vehicle": {"type": "string"},
        "entered_from": {
            "type": "string",
            "enum": ["left_lane", "right_lane", "left_side_road", "right_side_road", "none"],
        },
        "start_time_s": {"type": "number"},
        "end_time_s": {"type": "number"},
        "evidence": {"type": "string"},
    },
    "required": ["cut_in", "vehicle", "entered_from", "start_time_s", "end_time_s", "evidence"],
}

SINGLE_SCHEMA = {
    "type": "object",
    "properties": {
        "cut_in": {"type": "boolean"},
        "vehicle": {"type": "string"},
        "evidence": {"type": "string"},
    },
    "required": ["cut_in", "vehicle", "evidence"],
}


def extract_frames(video, out_dir, fps, start, end, crop, height):
    """Cắt frame bằng ffmpeg. Trả về danh sách (thời điểm giây, đường dẫn ảnh)."""
    vf = []
    if crop:
        vf.append(f"crop={crop}")
    vf += [f"fps={fps}", f"scale=-2:{height}"]
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    if end is not None:
        cmd += ["-to", str(end)]
    cmd += ["-i", str(video), "-vf", ",".join(vf), str(out_dir / "%03d.jpg")]
    subprocess.run(cmd, check=True)
    frames = sorted(out_dir.glob("*.jpg"))
    t0 = start or 0.0
    return [(round(t0 + i / fps, 2), p) for i, p in enumerate(frames)]


def b64(path):
    return base64.b64encode(path.read_bytes()).decode()


def ask(model, prompt, images, schema, num_ctx):
    body = {
        "model": model,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "num_ctx": num_ctx},
        "messages": [{"role": "user", "content": prompt, "images": [b64(p) for p in images]}],
    }
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        resp = json.load(r)
    return {
        "answer": json.loads(resp["message"]["content"]),
        "seconds": round(time.time() - t, 1),
        "prompt_tokens": resp.get("prompt_eval_count"),
    }


def run_multi(frames, fps, model, num_ctx):
    times = ", ".join(f"image {i + 1} = t {t:.1f}s" for i, (t, _) in enumerate(frames))
    prompt = (
        f"You are given {len(frames)} images from a FRONT dashcam of the ego vehicle, "
        f"sampled at {fps} Hz and shown in time order ({times}). Treat them as one short video.\n"
        f"{CUTIN_DEFINITION}\n"
        "Watch how each vehicle's position changes across the images. Answer in JSON: "
        "cut_in (true/false); vehicle (short description, or 'none'); entered_from; "
        "start_time_s (when the vehicle starts moving toward the ego lane, -1 if none); "
        "end_time_s (when it is fully in front of the ego vehicle, -1 if none); "
        "evidence (one or two sentences referring to image numbers)."
    )
    return ask(model, prompt, [p for _, p in frames], MULTI_SCHEMA, num_ctx)


def run_single(frames, model, num_ctx):
    prompt = (
        "You are given ONE image from a FRONT dashcam of the ego vehicle.\n"
        f"{CUTIN_DEFINITION}\n"
        "Based only on this image, is a cut-in happening right now? Answer in JSON: "
        "cut_in (true/false); vehicle (short description, or 'none'); evidence (one sentence)."
    )
    out = []
    for t, p in frames:
        r = ask(model, prompt, [p], SINGLE_SCHEMA, num_ctx)
        r["t"] = t
        out.append(r)
        print(f"t={t:4.1f}s  cut_in={r['answer']['cut_in']!s:5}  {r['answer']['vehicle']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--mode", choices=["single", "multi"], default="multi")
    ap.add_argument("--model", default="qwen2.5vl:7b")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--crop", default="1348:1080:286:0", help="ffmpeg crop w:h:x:y, '' để tắt")
    ap.add_argument("--height", type=int, default=448)
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        frames = extract_frames(
            args.video, Path(tmp), args.fps, args.start, args.end, args.crop, args.height
        )
        print(f"{len(frames)} frames, t = {frames[0][0]}s -> {frames[-1][0]}s")
        if args.mode == "multi":
            result = run_multi(frames, args.fps, args.model, args.num_ctx)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            result = run_single(frames, args.model, args.num_ctx)

    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.video.stem}_{args.mode}_{args.start or 0}-{args.end or 'end'}"
    (args.out / f"{tag}.json").write_text(
        json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "result": result},
                   indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
