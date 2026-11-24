"""Attributes at time t: one row of every file of the clip (standard and raw), column by column, with the
unit and meaning where they are known. Unknown columns are shown as they are, without a guessed meaning."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from ..data.nav import epoch_ns
from .catalog import Catalog
from .data import bundle
from .raw import CSV_SENSORS, LIDAR_DIR, _csv, _lidar_files

# column -> (unit, meaning); only what the code / notes / VF docs establish
EGO_COLS = {
    "t_us": ("µs", "thời điểm trên trục clip (0 = frame camera sớm nhất)"),
    "x": ("m", "vị trí gốc xe theo hướng đông (ENU, gốc tại điểm NAV đầu)"),
    "y": ("m", "vị trí theo hướng bắc"),
    "z": ("m", "độ cao so với điểm NAV đầu"),
    "qx": ("", "hướng xe, quaternion"), "qy": ("", "hướng xe, quaternion"),
    "qz": ("", "hướng xe, quaternion"), "qw": ("", "hướng xe, quaternion"),
    "vx": ("m/s", "vận tốc hướng đông"), "vy": ("m/s", "vận tốc hướng bắc"), "vz": ("m/s", "vận tốc hướng lên"),
    "pos_std": ("m", "độ lệch chuẩn vị trí (max của lat, lon)"),
    "heading_std": ("độ", "độ lệch chuẩn hướng"),
}
CSV_COLS = {
    "Timestamp": ("", "đồng hồ máy ghi, <giây>-<nano giây> (rung vài ms)"),
    "GPSWeek": ("", "tuần GPS"), "GPSTime": ("s", "giây trong tuần GPS; prep dùng cột này làm mốc thời gian"),
    "Latitude": ("độ", "vĩ độ"), "Longitude": ("độ", "kinh độ"), "Altitude": ("m", "độ cao"),
    "Ve": ("m/s", "vận tốc hướng đông"), "Vn": ("m/s", "vận tốc hướng bắc"), "Vu": ("m/s", "vận tốc hướng lên"),
    "V_2D": ("m/s", "tốc độ trên mặt phẳng"), "Heading": ("độ", "hướng la bàn của xe"),
    "Pitch": ("độ", "góc chúc"), "Roll": ("độ", "góc nghiêng"),
    "Latitude_std": ("m", "độ lệch chuẩn vĩ độ"), "Longitude_std": ("m", "độ lệch chuẩn kinh độ"),
    "Heading_std": ("độ", "độ lệch chuẩn hướng"),
    "vehicle_speed": ("km/h", "tốc độ xe báo từ xe"),
    "steer_angle": ("", "góc vô lăng"),
}


def _num(v):
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else float(np.round(v, 6))
    if isinstance(v, (np.integer,)):
        return int(v)
    return v if isinstance(v, (int, str, bool)) or v is None else str(v)


def _row(name: str, value, cols: dict) -> dict:
    unit, desc = cols.get(name, ("", ""))
    return {"name": name, "value": _num(value), "unit": unit, "desc": desc}


@lru_cache(maxsize=16)
def _csv_frame(path: str, t_origin_ns: int) -> tuple[pd.DataFrame, np.ndarray]:
    d = pd.read_csv(path, dtype={"Timestamp": str})
    t = (epoch_ns(d["Timestamp"]) - t_origin_ns) / 1e9
    order = np.argsort(t, kind="stable")
    return d.iloc[order].reset_index(drop=True), t[order]


def _nearest(ts: np.ndarray, t: float) -> int:
    i = int(np.searchsorted(ts, t))
    if i == 0:
        return 0
    if i >= len(ts):
        return len(ts) - 1
    return i if ts[i] - t < t - ts[i - 1] else i - 1


def _calib_rows(calib: dict, cameras: list[str]) -> list[dict]:
    """Where each sensor sits on the car (vehicle frame: x forward, y left, z up) and where it looks."""
    ext, intr, off = calib.get("extrinsics", {}), calib.get("intrinsics", {}), calib.get("sensor_offset_ms", {})
    rows = [{"name": "period_id", "value": calib.get("period_id"), "unit": "",
             "desc": f"có hiệu lực {calib.get('valid_from')} tới {calib.get('valid_to')}"}]
    for name in [*cameras, *(k for k in ext if not k.startswith("CAM_"))]:
        if name not in ext:
            continue
        T = np.asarray(ext[name], dtype=float)
        if name.startswith("CAM_"):  # stored vehicle -> camera (OpenCV axes): invert, optical axis = camera z
            pos, look = -T[:3, :3].T @ T[:3, 3], T[2, :3]
        else:  # stored sensor -> vehicle: sensor x axis
            pos, look = T[:3, 3], T[:3, 0]
        yaw = int(round(math.degrees(math.atan2(look[1], look[0]))))
        what = "hướng nhìn" if name.startswith(("CAM_", "LIDAR_")) else "trục x hướng"
        desc = [f"{what} {yaw:+d}° (0 = mũi xe, + sang trái)"]
        if name in intr:
            desc.append(f"tiêu cự {intr[name]['camera_matrix'][0][0]:.0f} px")
        if name in off:
            desc.append(f"lệch giờ {off[name]} ms")
        rows.append({"name": name, "value": ", ".join(f"{round(float(v), 2) + 0.0:.2f}" for v in pos), "unit": "m", "desc": "; ".join(desc)})
    return rows


def fields(cat: Catalog, clip_id: str, t: float) -> dict:
    clip, _, _ = bundle(cat, clip_id)
    origin = int(clip.meta["t_origin_epoch_ns"])
    t_us = t * 1e6
    sec: dict[str, dict] = {}

    m = clip.meta
    sec["meta"] = {"title": "meta.json", "file": "meta.json", "rows": [
        _row("clip_id", m["clip_id"], {}),
        _row("vehicle", m.get("vehicle"), {}),
        {"name": "t_origin_epoch_ns", "value": m["t_origin_epoch_ns"], "unit": "ns", "desc": "mốc 0 của clip (epoch)"},
        {"name": "duration_us", "value": m["duration_us"], "unit": "µs", "desc": "độ dài clip"},
        {"name": "cameras", "value": len(m["cameras"]), "unit": "", "desc": ", ".join(m["cameras"])},
        {"name": "local_origin", "value": ", ".join(f"{k} {v}" for k, v in m["local_origin"].items()), "unit": "",
         "desc": "gốc hệ ENU = điểm NAV đầu"},
        {"name": "nav_clock_offset_s", "value": _num(m.get("nav_clock_offset_s")), "unit": "s",
         "desc": "lệch giữa GPSTime và đồng hồ máy ghi"},
        _row("prep_version", m.get("prep_version"), {}),
    ]}

    i = _nearest(clip.ego_t.astype(float), t_us)
    ego = pd.read_parquet(clip.dir / "egomotion.parquet")
    r = ego.iloc[i]
    yaw = float(Rotation.from_quat(r[["qx", "qy", "qz", "qw"]].to_numpy(float)).as_euler("zyx", degrees=True)[0])
    rows = [_row(c, r[c], EGO_COLS) for c in ego.columns]
    rows.append({"name": "(tính) yaw", "value": round(yaw, 2), "unit": "độ", "desc": "từ quaternion, 0 = hướng đông, ngược chiều kim đồng hồ"})
    rows.append({"name": "(tính) tốc độ", "value": round(float(np.hypot(r["vx"], r["vy"])), 3), "unit": "m/s", "desc": "√(vx² + vy²)"})
    sec["egomotion"] = {"title": "egomotion.parquet", "file": "egomotion.parquet",
                        "note": f"dòng {i + 1} / {len(ego)} gần {t:.2f} s nhất", "rows": rows}

    frows = []
    for cam in clip.cameras:
        ft = clip.frame_t[cam]
        k = max(0, int(np.searchsorted(ft, t_us, side="right")) - 1)
        frows.append({"name": cam, "value": f"frame {k}", "unit": "",
                      "desc": f"t_us {int(ft[k])}, {clip.frame_name[cam][k]}"})
    sec["frames"] = {"title": "camera/<camera>.timestamps.parquet", "file": "camera/",
                     "note": "frame mới nhất không sau con trỏ của mỗi camera (cột frame_idx, t_us, src_name)", "rows": frows}

    hit = [iv for iv in clip.intervals if iv["start_us"] <= t_us <= iv["end_us"]]
    q = json.loads((clip.dir / "quality.json").read_text())
    sec["quality"] = {"title": "quality.json", "file": "quality.json",
                      "note": f"{len(clip.intervals)} đoạn lỗi trong clip; {len(hit)} đoạn chứa con trỏ",
                      "rows": [{"name": iv["kind"], "value": f"{iv['start_us'] / 1e6:.2f}–{iv['end_us'] / 1e6:.2f} s",
                                "unit": "", "desc": iv.get("camera") or ""} for iv in hit]
                      + [{"name": f"ngưỡng {k}", "value": _num(v), "unit": "", "desc": ""} for k, v in q.get("thresholds", {}).items()]}

    calib = json.loads((clip.dir / "calibration.json").read_text())
    sec["calibration"] = {"title": "calibration.json", "file": "calibration.json",
                          "note": "vị trí x, y, z của cảm biến trên xe (x trước, y trái, z lên); không đổi theo thời gian",
                          "rows": _calib_rows(calib, list(clip.cameras))}

    for s in CSV_SENSORS:
        p = _csv(clip.source, s)
        if p is None:
            continue
        d, ts = _csv_frame(str(p), origin)
        j = _nearest(ts, t)
        sec[s.lower()] = {"title": f"OTHERS/{s}/{p.name}", "file": str(Path("OTHERS") / s / p.name),
                          "note": f"dòng {j + 1} / {len(d)}, lúc {ts[j]:.3f} s (gần con trỏ nhất)",
                          "rows": [_row(c, d.iloc[j][c], CSV_COLS) for c in d.columns]}

    files, lt = _lidar_files(clip.source, origin)
    if files:
        j = _nearest(lt, t)
        sec["lidar"] = {"title": str(LIDAR_DIR), "file": str(LIDAR_DIR / files[j].name),
                        "note": f"lần quét {j + 1} / {len(files)}", "rows": [
                            {"name": "file", "value": files[j].name, "unit": "", "desc": "tên file = thời điểm quét (epoch)"},
                            {"name": "t", "value": round(float(lt[j]), 4), "unit": "s", "desc": "trên trục clip"}]}
    return {"t": t, "sections": sec}
