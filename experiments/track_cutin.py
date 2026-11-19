"""SPIKE (thử nghiệm, chưa phải code chính): phát hiện cut-in chỉ từ video
bằng YOLO + ByteTrack + luật trên quỹ đạo khung.

Ý tưởng:
  1. YOLO khoanh khung xe 4 bánh (car/bus/truck) trong từng frame.
  2. ByteTrack gắn ID cho mỗi xe qua các frame -> quỹ đạo khung theo thời gian.
  3. Vùng làn ego = hình thang vẽ tay trong ảnh (camera gắn cố định).
     Điểm đại diện của xe = giữa cạnh dưới khung (chỗ bánh xe chạm đường).
  4. Luật cut-in: xe đang ở GẦN, NGOÀI vùng ít nhất `min_out` frame, rồi vào TRONG vùng
     và ở lại liên tục ít nhất `min_in` frame.
       start = lúc xe bắt đầu tiến lại gần vùng (khoảng cách tới vùng < `approach_px`)
       end   = frame đầu tiên của đoạn ở trong vùng liên tục

Chạy (env conda `tagdrive`):
  python track_cutin.py ../../temp/sample_data_1.mp4

Đầu ra trong outputs/<tên video>_track/: tracks.csv, tags.json, annotated.mp4, lateral.png
License: ultralytics là AGPL-3.0, chỉ dùng cho thử nghiệm.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

VEHICLE_CLASSES = {2: "car", 5: "bus", 7: "truck"}  # COCO ids


class Corridor:
    """Hình thang làn ego, cho bởi 2 cạnh (mỗi cạnh qua 2 điểm) và giới hạn y_min."""

    def __init__(self, left, right, y_min):
        self.left, self.right, self.y_min = left, right, y_min

    @staticmethod
    def _x_at(line, y):
        (x1, y1), (x2, y2) = line
        return x1 + (y - y1) * (x2 - x1) / (y2 - y1)

    def signed_dist(self, x, y):
        """< 0: bên trong (độ sâu tính bằng px); > 0: khoảng cách tới cạnh gần nhất."""
        xl, xr = self._x_at(self.left, y), self._x_at(self.right, y)
        return max(xl - x, x - xr)

    def near(self, y):
        return y >= self.y_min

    def polygon(self, h):
        ys = [self.y_min, h]
        pts = [(self._x_at(self.left, y), y) for y in ys]
        pts += [(self._x_at(self.right, y), y) for y in reversed(ys)]
        return np.array(pts, dtype=np.int32)


def run_tracking(video, crop, model_name, tracker, conf):
    model = YOLO(model_name)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cw, ch, cx, cy = crop
    rows, frames = [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = frame[cy:cy + ch, cx:cx + cw]
        res = model.track(frame, persist=True, tracker=tracker, conf=conf,
                          classes=list(VEHICLE_CLASSES), verbose=False)[0]
        if res.boxes.id is not None:
            for box, tid, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist(),
                                      res.boxes.conf.tolist(), res.boxes.cls.int().tolist()):
                rows.append({"frame": i, "t": round(i / fps, 3), "id": tid,
                             "cls": VEHICLE_CLASSES[k], "conf": round(c, 3),
                             "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]})
        frames.append(frame)
        i += 1
    cap.release()
    return rows, frames, fps


def detect_cutins(rows, corridor, fps, min_out, min_in, approach_px):
    by_id = defaultdict(list)
    for r in rows:
        cxb = (r["x1"] + r["x2"]) / 2
        r["d"] = corridor.signed_dist(cxb, r["y2"])
        r["near"] = corridor.near(r["y2"])
        r["inside"] = r["near"] and r["d"] < 0
        # cả hai góc đáy khung đều trong vùng = xe đã vào hẳn làn
        r["fully"] = r["near"] and max(corridor.signed_dist(r["x1"], r["y2"]),
                                       corridor.signed_dist(r["x2"], r["y2"])) < 0
        by_id[r["id"]].append(r)

    tags = []
    for tid, tr in by_id.items():
        tr.sort(key=lambda r: r["frame"])
        out_run = 0  # số frame liên tục ở gần nhưng ngoài vùng
        seen_out = False
        for j, r in enumerate(tr):
            if r["inside"]:
                # đủ dài liên tục trong vùng?
                k = j
                while k < len(tr) and tr[k]["inside"]:
                    k += 1
                if seen_out and k - j >= min_in:
                    end = r
                    # start: lùi lại tới lúc xe bắt đầu cách vùng < approach_px
                    s = j
                    while s - 1 >= 0 and not tr[s - 1]["inside"] and tr[s - 1]["d"] < approach_px:
                        s -= 1
                    start = tr[s]
                    fully = next((x for x in tr[j:] if x["fully"]), None)
                    seg = tr[s:k]
                    tags.append({
                        "tag": "cut_in",
                        "track_id": tid,
                        "cls": r["cls"],
                        "start_s": start["t"],
                        "enter_s": end["t"],
                        "end_s": fully["t"] if fully else None,
                        "confidence": round(float(np.mean([x["conf"] for x in seg])), 3),
                        "side": "right" if tr[max(s - 1, 0)]["x1"] > end["x1"] else "left",
                    })
                    break
                out_run = 0
            elif r["near"]:
                out_run += 1
                if out_run >= min_out:
                    seen_out = True
            else:
                out_run = 0
    return tags, by_id


def save_outputs(out_dir, rows, frames, fps, corridor, tags, by_id):
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = ["frame", "t", "id", "cls", "conf", "x1", "y1", "x2", "y2", "d", "inside"]
    with open(out_dir / "tracks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out_dir / "tags.json").write_text(json.dumps(tags, indent=2))

    # video có vẽ khung + ID + vùng làn
    h, wdt = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (wdt, h))
    poly = corridor.polygon(h)
    cut_ids = {t["track_id"] for t in tags}
    per_frame = defaultdict(list)
    for r in rows:
        per_frame[r["frame"]].append(r)
    for i, fr in enumerate(frames):
        img = fr.copy()
        cv2.polylines(img, [poly], True, (0, 255, 255), 3)
        for r in per_frame[i]:
            color = (0, 0, 255) if r["id"] in cut_ids else ((0, 255, 0) if r["inside"] else (255, 200, 0))
            p1, p2 = (int(r["x1"]), int(r["y1"])), (int(r["x2"]), int(r["y2"]))
            cv2.rectangle(img, p1, p2, color, 3)
            cv2.putText(img, f"#{r['id']} {r['cls']}", (p1[0], p1[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            cv2.circle(img, (int((r["x1"] + r["x2"]) / 2), int(r["y2"])), 7, color, -1)
        cv2.putText(img, f"t={i / fps:.2f}s", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        vw.write(img)
    vw.release()

    # biểu đồ khoảng cách tới vùng làn theo thời gian, cho các track đủ dài
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    for tid, tr in by_id.items():
        if len(tr) < fps * 0.5:
            continue
        ax.plot([r["t"] for r in tr], [r["d"] for r in tr],
                lw=3 if tid in cut_ids else 1, label=f"#{tid} {tr[0]['cls']}")
    ax.axhline(0, color="k", ls="--", lw=1)
    for t in tags:
        ax.axvspan(t["start_s"], t["end_s"] or t["enter_s"], color="red", alpha=0.15)
        ax.axvline(t["enter_s"], color="red", ls=":", lw=1)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("khoảng cách tới vùng làn ego (px), < 0 là bên trong")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "lateral.png", dpi=100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--crop", default="1348:1080:286:0", help="w:h:x:y")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--min-out", type=int, default=10, help="frame ngoài vùng trước đó")
    ap.add_argument("--min-in", type=int, default=10, help="frame trong vùng liên tục")
    ap.add_argument("--approach-px", type=float, default=250)
    ap.add_argument("--y-min", type=float, default=760, help="chỉ xét xe có đáy khung thấp hơn mức này (xe gần)")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    crop = tuple(int(v) for v in args.crop.split(":"))
    corridor = Corridor(left=((380, 1000), (560, 650)), right=((1250, 1000), (800, 650)), y_min=args.y_min)

    rows, frames, fps = run_tracking(args.video, crop, args.model, args.tracker, args.conf)
    tags, by_id = detect_cutins(rows, corridor, fps, args.min_out, args.min_in, args.approach_px)
    out_dir = args.out / f"{args.video.stem}_track"
    save_outputs(out_dir, rows, frames, fps, corridor, tags, by_id)

    print(f"{len(frames)} frames @ {fps:g}fps, {len(by_id)} tracks")
    for tid, tr in sorted(by_id.items(), key=lambda kv: -len(kv[1]))[:8]:
        print(f"  #{tid:<3} {tr[0]['cls']:5} frames {tr[0]['frame']:>3}-{tr[-1]['frame']:<3} "
              f"({len(tr)} lần thấy)  inside={sum(r['inside'] for r in tr)}")
    print("tags:", json.dumps(tags, indent=2))


if __name__ == "__main__":
    main()
