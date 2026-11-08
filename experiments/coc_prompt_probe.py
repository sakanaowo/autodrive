"""Chạy bước 3 của alpamayo-coc-autolabeler (VLM viết CoC) trên video không có egomotion.

- Dùng nguyên văn prompt `coc_labeling/prompts/vlm/coc.py` của repo (import trực tiếp).
- Giữ đúng thứ tự 8 tin nhắn như `CoCAgent._build_input_message_with_prompt`.
- Meta-action và tốc độ ego: không có (video thường không kèm egomotion), ghi rõ là "not available".
- Gọi qwen2.5vl qua ollama thay cho vLLM.

Ví dụ:
  python coc_prompt_probe.py ../../temp/sample_data_1.mp4 --keyframe 2.0
"""

import argparse
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from cutin_probe import b64, extract_frames

REPO_SRC = Path(__file__).resolve().parents[2] / "alpamayo-coc-autolabeler" / "src"
sys.path.insert(0, str(REPO_SRC))
from coc_labeling.prompts.vlm import coc as P  # noqa: E402

SCHEMA = {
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


def build_messages(frames, keyframe, fps):
    hist = sum(1 for t, _ in frames if t < keyframe)
    dur = len(frames) / fps
    images_prompt = (
        f"These are front-view image frames at **{fps:g} Hz** captured by the ego vehicle.\n"
        f"The input video length is {dur:g} seconds, with {hist / fps:g} seconds of historical "
        f"window and {dur - hist / fps:g} seconds of future window."
    )
    na = "Not available for this clip. Rely on the images only."
    return [
        {"role": "system", "content": P.system},
        {"role": "user", "content": images_prompt},
        {"role": "user", "content": "", "images": [b64(p) for _, p in frames]},
        {"role": "user", "content": P.meta_action_prompt},
        {"role": "user", "content": na},
        {"role": "user", "content": P.ego_state_prompt},
        {"role": "user", "content": na},
        {"role": "user", "content": P.output_prompts},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--keyframe", type=float, default=2.0, help="giây; frame trước mốc này là history")
    ap.add_argument("--model", default="qwen2.5vl:7b")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--crop", default="1348:1080:286:0")
    ap.add_argument("--height", type=int, default=448)
    ap.add_argument("--num-ctx", type=int, default=32768)
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        frames = extract_frames(args.video, Path(tmp), args.fps, None, None, args.crop, args.height)
        messages = build_messages(frames, args.keyframe, args.fps)
    body = {
        "model": args.model,
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0, "num_ctx": args.num_ctx},
        "messages": messages,
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.load(r)
    result = {
        "answer": json.loads(resp["message"]["content"]),
        "seconds": round(time.time() - t, 1),
        "prompt_tokens": resp.get("prompt_eval_count"),
        "frames": len(frames),
        "keyframe": args.keyframe,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.video.stem}_cocprompt_kf{args.keyframe}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
