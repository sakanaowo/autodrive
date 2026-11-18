---
phase: design
title: System Design & Architecture
description: Thiết kế converter clip VF -> clip chuẩn (chỉ mục ảnh JPG gốc) và loader mẫu train theo t0
---

# System Design & Architecture

## Architecture Overview

```mermaid
graph TD
  Raw["Clip thô VF<br/>CAMERA/CAM_P_*/*.jpg<br/>OTHERS/NAV, VEHICLE_INFO<br/>Calibration_params"] --> Conv[prep.convert.convert_clip]
  Conv --> Idx[prep.convert.index_camera]
  Conv --> Ego[prep.egomotion.load_nav_egomotion]
  Conv --> Cal[data.calib: chọn khoảng ngày]
  Conv --> Q[prep.quality]
  Idx --> Out[("data/processed/&lt;clip_id&gt;/")]
  Ego --> Out
  Cal --> Out
  Q --> Out
  Out --> Load[prep.sample.load_sample]
  Raw -. "JPG gốc qua source_dir" .-> Load
  Load --> S["mẫu: ảnh + quỹ đạo trong hệ xe tại t0"]
```

- Package con mới `tagdrive.prep`, tách khỏi `tagdrive.data` (đầu vào tagger) vì đầu ra phục vụ train model, không phục vụ tagger.
- Dùng lại `tagdrive.data.calib` để đọc calibration theo ngày; dùng lại hàm parse timestamp `<sec>-<nsec>` của `data.nav` và `data.frames`.
- Thư viện mới, gom vào extra `prep` trong `pyproject.toml`:
  - `scipy`: `Rotation`, `Slerp` cho quay 3D;
  - `pyarrow`: đọc/ghi parquet.
- Ảnh không chép, không nén lại: clip chuẩn chỉ giữ chỉ mục (thời điểm thật + tên file JPG); loader đọc JPG gốc bằng OpenCV.

## Data Models

### Thư mục clip chuẩn

```
data/processed/<clip_id>/
  meta.json
  calibration.json
  egomotion.parquet
  quality.json
  camera/
    CAM_P_F.timestamps.parquet
    ... (8 camera)
```

Ảnh nằm ở `<source_dir>/CAMERA/<CAM>/*.jpg` (clip thô). Dời clip thô thì chạy lại converter (0.1 s/clip).

**Mốc thời gian chung**: `t_us` (int64, µs) tính từ frame camera sớm nhất của clip, giống `t0_us` của Alpamayo. Epoch gốc lưu trong `meta.json`.

### `meta.json`

| Khoá | Ý nghĩa |
|---|---|
| `clip_id` | Tên thư mục clip thô |
| `source_dir` | Đường dẫn tuyệt đối tới clip thô, nơi loader đọc JPG |
| `vehicle` | vd `VF6_01` |
| `t_origin_epoch_ns` | Epoch (ns) ứng với `t_us = 0` |
| `duration_us` | Độ dài phần có camera |
| `cameras` | Danh sách camera đã lập chỉ mục |
| `frames` | Số frame mỗi camera |
| `local_origin` | lat, lon, alt (WGS84) của gốc hệ ENU cục bộ |
| `nav_clock_offset_s` | Host clock − GPS time của NAV (≈ −18 s leap + trễ ghi log) |
| `sensor_offset_ms` | Chép nguyên từ file calibration, chưa áp (giả định A3) |
| `prep_version`, `config` | `tagdrive.__version__` và toàn bộ `PrepConfig` |

### `camera/<CAM>.timestamps.parquet`

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `frame_idx` | int32 | Thứ tự frame theo thời gian (0, 1, …) |
| `t_us` | int64 | Thời điểm thật của frame |
| `src_name` | str | Tên file JPG gốc |

Camera ghi ~30 Hz nhưng không đều (có frame trễ, frame thiếu). Thời gian luôn lấy từ bảng này, không suy từ fps.

### `egomotion.parquet` (tần số gốc NAV, ~100 Hz)

| Cột | Ý nghĩa |
|---|---|
| `t_us` | Thời gian, cùng mốc với camera (có thể âm: NAV dài hơn camera) |
| `x, y, z` | Vị trí gốc xe trong hệ ENU cục bộ (m): x đông, y bắc, z lên |
| `qx, qy, qz, qw` | Hướng hệ xe trong hệ ENU (quaternion) |
| `vx, vy, vz` | Vận tốc trong hệ ENU (m/s), lấy từ `Ve, Vn, Vu` |
| `pos_std, heading_std` | Độ lệch chuẩn từ NAV, phục vụ kiểm tra chất lượng |

### `quality.json`

```json
{
  "thresholds": {"camera_gap_factor": 1.5, "pos_std_max_m": 0.1, "heading_std_max_deg": 0.5,
                 "speed_diff_max_mps": 0.5, "speed_mismatch_min_s": 1.0},
  "intervals": [
    {"kind": "camera_gap", "camera": "CAM_P_FL", "start_us": 8123000, "end_us": 8190000},
    {"kind": "nav_poor", "start_us": 0, "end_us": 0},
    {"kind": "speed_mismatch", "start_us": 0, "end_us": 0}
  ]
}
```

Ngưỡng nằm trong `configs/prep.yaml`, chép vào `quality.json` để biết clip được kiểm tra với ngưỡng nào.

## API Design

```python
# tagdrive.prep.convert
def convert_clip(raw_dir: Path, out_root: Path, cfg: PrepConfig,
                 cameras: list[str] | None = None, overwrite: bool = False) -> Path: ...

# tagdrive.prep.sample
class InvalidSample(ValueError): ...

def valid_t0s(clip_dir: Path, step_us: int = 100_000, cameras: list[str] | None = None,
              **window) -> np.ndarray: ...

def load_sample(clip_dir: Path, t0_us: int, cameras: list[str] | None = None,
                num_history_steps: int = 16, num_future_steps: int = 64,
                time_step: float = 0.1, num_frames: int = 4) -> dict[str, Any]: ...
```

`load_sample` trả về dict numpy, cùng tên khoá với `load_physical_aiavdataset` (bỏ chiều batch, không phụ thuộc torch):

| Khoá | Shape |
|---|---|
| `image_frames` | (N_cam, num_frames, 3, H, W) uint8, RGB |
| `camera_names` | list[str] (thay cho `camera_indices` của NVIDIA vì bộ camera khác) |
| `ego_history_xyz`, `ego_history_rot` | (num_history_steps, 3), (num_history_steps, 3, 3) |
| `ego_future_xyz`, `ego_future_rot` | (num_future_steps, 3), (num_future_steps, 3, 3) |
| `absolute_timestamps` | (N_cam, num_frames) int64: thời điểm thật của frame được chọn, µs theo mốc clip |
| `relative_timestamps` | (N_cam, num_frames) float32: giây tính từ `camera_tmin` (như `alpamayo2`) |
| `camera_tmin` | int: frame sớm nhất trong mẫu, µs |
| `ego_t0_relative`, `ego_t0_frame_idx` | float (giây từ `camera_tmin`), int (= num_frames − 1) |
| `ego_history_tvals`, `ego_future_tvals` | (num_history_steps,), (num_future_steps,) float32, giây so với t0 |
| `t0_us`, `clip_id` | |

Không có chiều batch `(1, 1, T, ...)` như bản NVIDIA: đây là mẫu của dataset, batch do collate thêm.

`load_sample` ném `InvalidSample` khi:
- cửa sổ [t0 − 1.5 s, t0 + 6.4 s] ra ngoài egomotion;
- ảnh đầu tiên (t0 − 0.3 s) trước frame đầu của camera;
- cửa sổ chạm khoảng lỗi trong `quality.json`: `nav_poor`, `speed_mismatch` xét cả cửa sổ quỹ đạo; `camera_gap` chỉ xét cửa sổ ảnh [t0 − 0.3 s, t0] của camera được yêu cầu (sửa khi triển khai: mẫu không dùng ảnh sau t0).

Triển khai thêm class `PreparedClip(clip_dir)` (đọc clip một lần, có `check`, `valid_t0s`, `sample`, `read_image`); `load_sample` và `valid_t0s` gọi qua class này. Ảnh mỗi mốc là JPG mới nhất có thời điểm không sau mốc đó (như `VideoReader` của `physical_ai_av`); quỹ đạo nội suy cubic spline cho vị trí, slerp cho hướng (như `Interpolator` của `physical_ai_av`). Không đọc được file thì ném `FileNotFoundError` (gợi ý chạy lại converter).

## Component Breakdown

| Module | Việc |
|---|---|
| `prep/config.py` | `PrepConfig` (đọc `configs/prep.yaml`): ngưỡng chất lượng |
| `prep/egomotion.py` | `geodetic_to_enu`; `nav_attitude(heading, pitch, roll)` -> Rotation hệ NAV trong ENU; `apply_mount(T_sensor_vehicle)` -> pose gốc xe; `interpolate(ego, t_us)`: nội suy tuyến tính vị trí, `Slerp` cho hướng |
| `prep/quality.py` | `camera_gaps`, `nav_poor`, `speed_mismatch` -> danh sách khoảng; `overlaps(intervals, start, end, camera)` |
| `prep/convert.py` | `index_camera` (JPG -> bảng timestamp); điều phối: đọc thô, gọi các module, ghi thư mục clip (ghi vào thư mục tạm rồi đổi tên, tránh để lại clip dở) |
| `prep/sample.py` | `PreparedClip`, `load_sample`, `valid_t0s` |
| `scripts/prep_clip.py` | CLI cho converter |
| `scripts/check_sample.py` | Chiếu quỹ đạo tương lai lên `CAM_P_F` tại t0, vẽ BEV và tốc độ, lưu PNG |

### Phép biến đổi pose

0. Thời gian: `GPSWeek`/`GPSTime` -> UTC, cộng trung vị (host − UTC) của log (`Timestamp` là giờ ghi log, nhiễu ±10 ms).
1. Lat/lon/alt -> ECEF -> ENU, gốc là mẫu NAV đầu tiên của clip (công thức WGS84, viết bằng numpy).
2. Hướng NAV trong ENU: yaw = 90° − `Heading` (Heading là góc la bàn, 0 = bắc, theo chiều kim đồng hồ), rồi pitch, roll. Euler nội tại ZXY = (−Heading, Pitch, Roll), hệ NAV phải–trước–lên; đã xác minh trên VF6_01 (task 1.3).
3. Dời về gốc xe: `T_enu_vehicle = T_enu_nav · inv(T_vehicle_nav)`. Giá trị `NAV` trong calibration (`R` quay 90° quanh z, `t = (0, 0, 0.579)`) được hiểu là `T_vehicle_nav` (sensor -> vehicle); đã xác minh trên VF6_01 (task 1.3).
4. Trong `load_sample`: `xyz_local = R_t0⁻¹ (xyz − xyz_t0)`, `rot_local = R_t0⁻¹ R`, giống hệt Alpamayo.

## Design Decisions

| Quyết định | Lý do | Phương án đã loại |
|---|---|---|
| Lưu theo clip, cắt mẫu lúc đọc | Không nhân bản ảnh cho mỗi t0; đổi cửa sổ không phải xử lý lại | npz tính sẵn mỗi t0 |
| Mốc `t_us` từ frame camera sớm nhất | Khớp `t0_us` của Alpamayo; NAV dài hơn camera nên có `t_us` âm là bình thường | Mốc theo NAV |
| Egomotion ở tần số gốc, nội suy lúc đọc | Không mất thông tin; loader quyết định bước thời gian | Resample 10 Hz lúc convert |
| ENU cục bộ cho mỗi clip | Số nhỏ, đơn vị mét, không lộ toạ độ tuyệt đối trong mẫu | UTM (phải chọn zone), ECEF (số lớn) |
| Giữ JPG gốc, chỉ lập chỉ mục | Nguồn VF đã là ảnh; loader chỉ cần 4 ảnh mỗi camera. Đo trên VF6_01: H.264 CRF 17 nặng 109% JPG, PSNR 38.8 dB; CRF 23 nặng 63%, 34.3 dB. Nén lại mất chất lượng mà không tiết kiệm đáng kể | Nén H.264/H.265 như video của NVIDIA (nguồn của NVIDIA vốn là video) |
| Giữ đủ ~30 Hz | t0 từ tag không rơi đúng lưới 0.1 s; tracker chạy 30 Hz. Paper cũng lưu video 30 fps | Giữ 10 Hz (không có trong paper) |
| `camera_names` thay `camera_indices` | Bộ camera VF khác NVIDIA, chỉ số của NVIDIA không áp dụng được | Ánh xạ gượng sang camera NVIDIA |
| Không áp `sensor_offset` | Chưa biết dấu; lưu lại để áp sau bằng cách đổi `t_us` trong chỉ mục | Đoán dấu |

## Non-Functional Requirements

- Hiệu năng: convert một clip 20 s (8 camera) dưới 5 phút trên PC; `load_sample` 1 camera dưới 0.5 s. Đo trên VF6_01: 0.1 s và 0.03 s.
- Dung lượng: clip chuẩn chỉ thêm ~0.6 MB mỗi clip; ảnh dùng chung với clip thô.
- Tái lập: cùng đầu vào và config cho cùng egomotion và `quality.json`; `meta.json` ghi phiên bản.
- An toàn data: không ghi gì ra ngoài `VF/data/`; `data/processed/` nằm ngoài git và Syncthing.
