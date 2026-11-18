"""Task 1.3 of vf-dataset-prep: check egomotion conventions on a real clip (prints only).

Checks, each independent of the convention it tests where possible:
1. vehicle x axis vs NAV velocity course (heading sign + NAV extrinsic rotation);
2. speed from positions vs VEHICLE_INFO vehicle_speed;
3. yaw rate from orientations vs VEHICLE_INFO yaw_rate (sign);
4. pitch vs climb angle from Vu (pitch sign);
5. NAV AccX/AccY vs roll/pitch while driving steadily (gravity component, roll sign).

Usage: python experiments/verify_egomotion.py <raw_clip_dir>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from tagdrive.data.calib import load_sensor_extrinsic
from tagdrive.data.nav import epoch_ns
from tagdrive.prep.egomotion import load_nav_egomotion


def pct(a, q):
    return np.percentile(a, q)


def main(raw: Path):
    nav_csv = next((raw / "OTHERS" / "NAV").glob("*.csv"))
    vi_csv = next((raw / "OTHERS" / "VEHICLE_INFO").glob("*.csv"))
    first = sorted((raw / "CAMERA" / "CAM_P_F").glob("*.jpg"))[0].stem
    t_origin = int(epoch_ns(pd.Series([first]))[0])
    date = pd.Timestamp(t_origin, unit="ns", tz="Asia/Ho_Chi_Minh").date()
    T_vn = load_sensor_extrinsic(raw / "Calibration_params", date, sensor="NAV")
    print("T_vehicle_nav =\n", T_vn)

    ego, info = load_nav_egomotion(nav_csv, T_vn, t_origin)
    t = ego["t_us"].to_numpy() * 1e-6
    rot = Rotation.from_quat(ego[["qx", "qy", "qz", "qw"]].to_numpy())
    fwd = rot.apply([1.0, 0.0, 0.0])
    v = ego[["vx", "vy", "vz"]].to_numpy()
    speed_nav = np.hypot(v[:, 0], v[:, 1])
    print(f"NAV rows {len(ego)}, t = [{t[0]:.2f}, {t[-1]:.2f}] s, {info}")

    # 1. heading
    moving = speed_nav > 2.0
    course = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    yaw = np.degrees(np.arctan2(fwd[:, 1], fwd[:, 0]))
    dpsi = (yaw - course + 180) % 360 - 180
    print(f"\n1. yaw(vehicle x) - course(V), moving rows {moving.sum()}: "
          f"median {np.median(dpsi[moving]):+.2f} deg, p5 {pct(dpsi[moving], 5):+.2f}, p95 {pct(dpsi[moving], 95):+.2f}")

    # 2. speed vs VEHICLE_INFO (km/h)
    vi = pd.read_csv(vi_csv, dtype={"Timestamp": str})
    t_vi = (epoch_ns(vi["Timestamp"]) - t_origin) * 1e-9
    xyz = ego[["x", "y", "z"]].to_numpy()
    step = 10  # 0.1 s
    tm = t[step:]
    sp_pos = np.linalg.norm(xyz[step:, :2] - xyz[:-step, :2], axis=1) / (t[step:] - t[:-step])
    tc = tm - 0.05
    keep = (tc > t_vi.min()) & (tc < t_vi.max())
    sp_vi = np.interp(tc[keep], t_vi, vi["vehicle_speed"].to_numpy() / 3.6)
    diff = sp_pos[keep] - sp_vi
    print(f"\n2. speed(positions) - vehicle_speed: median {np.median(diff):+.3f} m/s, "
          f"|diff| < 0.3 for {np.mean(np.abs(diff) < 0.3) * 100:.1f}% of rows, "
          f"ratio median {np.median(sp_pos[keep][sp_vi > 2] / sp_vi[sp_vi > 2]):.4f}")
    sp_nav = np.interp(tc[keep], t, speed_nav)
    print(f"   speed(positions) - NAV V_2D: median {np.median(sp_pos[keep] - sp_nav):+.3f} m/s")

    # 3. yaw rate sign and unit; Heading has 0.01 deg resolution, so difference over 1 s
    yaw_u = np.unwrap(np.radians(yaw))
    n = 100
    yr = np.interp(t, (t[n:] + t[:-n]) / 2, (yaw_u[n:] - yaw_u[:-n]) / (t[n:] - t[:-n]))
    yr_vi = np.interp(t, t_vi, np.convolve(vi["yaw_rate"].to_numpy(), np.ones(50) / 50, "same"))
    inside = (t > t_vi.min() + 1) & (t < t_vi.max() - 1) & moving
    c = np.corrcoef(yr[inside], yr_vi[inside])[0, 1]
    k = np.polyfit(yr_vi[inside], np.degrees(yr[inside]), 1)[0]
    print(f"\n3. yaw rate (CCW +, 1 s) vs VEHICLE_INFO yaw_rate: corr {c:+.3f}, deg/s per unit {k:+.3f}")

    # 4. pitch sign: forward z component vs climb angle
    climb = np.degrees(np.arctan2(v[:, 2], speed_nav))
    pitch = np.degrees(np.arcsin(np.clip(fwd[:, 2], -1, 1)))
    print(f"\n4. pitch(vehicle x) range [{pitch.min():+.2f}, {pitch.max():+.2f}] deg; "
          f"corr(pitch, climb) moving {np.corrcoef(pitch[moving], climb[moving])[0, 1]:+.3f}")

    # 5. gravity components while driving steadily
    raw_nav = pd.read_csv(nav_csv, usecols=["Pitch", "Roll", "AccX", "AccY", "AccZ", "Timestamp"],
                          dtype={"Timestamp": str})
    raw_nav = raw_nav.iloc[np.argsort(epoch_ns(raw_nav["Timestamp"]), kind="stable")].reset_index(drop=True)
    steady = moving & (np.abs(np.degrees(yr)) < 1.0)
    for name, acc, ang, expect in [("AccX (right)", "AccX", "Roll", "-sin(roll)"),
                                   ("AccY (fwd)", "AccY", "Pitch", "+sin(pitch)")]:
        a = raw_nav[acc].to_numpy()[steady]
        s = np.sin(np.radians(raw_nav[ang].to_numpy()[steady]))
        print(f"5. {name}: mean {a.mean():+.4f} g; mean sin({ang}) {s.mean():+.4f}; "
              f"corr {np.corrcoef(a, s)[0, 1]:+.3f}  (convention expects {expect})")
    print(f"   AccZ mean {raw_nav['AccZ'].to_numpy()[steady].mean():+.4f} g")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
