---
phase: implementation
title: Implementation Guide
description: Ghi chép triển khai converter clip VF -> clip chuẩn và loader mẫu train
---

# Implementation Guide

## Development Setup

- Conda env `tagdrive`: `pip install -e ".[dev,lidar,prep]"`. Extra `prep` = `scipy` 1.18.1, `pyarrow` 26.0.1 (bản cài 2026-11-11).

## Code Structure

```
src/tagdrive/prep/
  config.py      PrepConfig + configs/prep.yaml
  egomotion.py   NAV CSV -> vehicle pose in local ENU (geodetic_to_enu, nav_attitude, apply_mount, interpolate)
  quality.py     camera_gaps, nav_poor, speed_mismatch, overlaps
  convert.py     index_camera (JPG -> timestamps.parquet), convert_clip: raw clip -> standard clip folder
  sample.py      PreparedClip (check, valid_t0s, sample, read_image), load_sample, valid_t0s, to_t0_frame
src/tagdrive/data/
  calib.py       + load_calibration_period, camera_calib_from_period; load_lidar_extrinsic -> load_sensor_extrinsic
  frames.py      + stamped_images (dùng chung với FrameSource)
  nav.py         + epoch_ns
configs/prep.yaml
scripts/prep_clip.py               CLI converter
scripts/check_sample.py            ảnh kiểm tra mẫu (quỹ đạo chiếu lên ảnh, BEV, tốc độ)
tests/test_prep_{config,egomotion,quality,convert,sample}.py
tests/helpers.py                   + write_nav, make_raw_clip, frame_level (clip thô tổng hợp)
experiments/verify_egomotion.py    task 1.3, chạy trên clip thật, chỉ in kết quả
```

## Implementation Notes

### Task 1.1 (2026-11-11)

- `PrepConfig` là dataclass frozen, `from_yaml` từ chối khoá lạ (cùng cách `CutInTagger.from_yaml`).
- Tên ngưỡng có đơn vị ở hậu tố (`pos_std_max_m`, `heading_std_max_deg`, `speed_diff_max_mps`): đơn vị `*_std` của NAV là m và độ, suy từ VF6_01 (xem requirements). Design doc đã cập nhật theo tên mới.
- Thêm `speed_mismatch_min_s` (1.0 s) so với design: lệch tốc độ ngắn hơn thì bỏ qua, tránh báo lỗi vì nhiễu đơn lẻ.

### Task 1.2 (2026-11-11)

- `data.nav.epoch_ns`: đọc timestamp `<sec>-<nsec>` thành int64 ns, dùng chung; `_epoch` cũ (float giây) gọi lại hàm này.
- Hướng NAV: Euler nội tại `ZXY` = (−Heading, Pitch, Roll), hệ NAV phải–trước–lên. Quy ước dấu (pitch > 0 mũi lên, roll > 0 bên phải thấp xuống) là giả định, kiểm ở task 1.3.
- Extrinsic NAV đọc theo chiều sensor -> vehicle. Bằng chứng trước khi test E2E: (1) với chiều này, ma trận cho hệ NAV phải–trước–lên, quy ước INS phổ biến; (2) `data.lidar` đã đọc extrinsic LiDAR theo chiều này và chiếu khớp ảnh (feature `tagdrive-scaffold`).
- Dùng cột `Heading` (INS), không dùng `Heading2` (GNSS hai ăng-ten).
- `pos_std` = max(`Latitude_std`, `Longitude_std`).
- Vận tốc lấy thẳng `Ve, Vn, Vu` của NAV; bỏ qua chênh do cánh tay đòn 0.58 m theo phương đứng (chỉ đáng kể khi xe chúc/nghiêng nhanh).

### Task 1.3 (2026-11-11): xác minh trên VF6_01

`python experiments/verify_egomotion.py <raw_clip_dir>`:

| Kiểm tra | Kết quả | Kết luận |
|---|---|---|
| Trục x xe so với hướng vận tốc NAV (xe chạy cả 60 s) | trung vị 0.00°, p5–p95 ±0.07° | Quy ước heading và chiều extrinsic NAV (sensor -> vehicle) đúng |
| Tốc độ từ vị trí (cửa sổ 0.1 s) so với `vehicle_speed` | lệch trung vị +0.029 m/s, 100% dòng < 0.3 m/s, tỷ lệ 1.007 | Đạt tiêu chí |
| Tốc độ từ vị trí so với `V_2D` của NAV | lệch trung vị 0.000 m/s | |
| Yaw rate (cửa sổ 1 s) so với `yaw_rate` VEHICLE_INFO | tương quan 0.76, độ dốc 1.05 | Dấu đúng (ngược chiều kim đồng hồ dương); `yaw_rate` có đơn vị deg/s |
| Pitch so với góc leo từ `Vu` | tương quan +0.43 | Dấu pitch đúng (độ dốc chỉ ±0.6°, nhiễu lớn) |
| `AccX` (phải) so với roll khi chạy đều | trung bình −0.0132 g, sin(roll) +0.0140 | Khớp −sin(roll): roll > 0 là bên phải thấp xuống |

**Lệch so với design: thời gian NAV lấy từ `GPSTime`, không lấy từ `Timestamp`.**
- Lần chạy đầu, tốc độ từ vị trí cao hơn `V_2D` 0.12 m/s và chỉ 61% dòng đạt < 0.3 m/s; trên cả clip thì quãng đường khớp tích phân vận tốc tới 0.03%. Vậy sai do thời gian, không do vị trí.
- `Timestamp` là giờ máy tính lúc ghi log: khoảng cách giữa hai dòng dao động 0–27 ms. `GPSWeek`/`GPSTime` cách đều đúng 0.01 s.
- `nav_time_ns`: GPS time -> UTC (trừ 18 leap second) rồi cộng trung vị (host − UTC) của log, để NAV vẫn nằm trên đồng hồ của camera. VF6_01: host − GPS = −17.972 s, tức host trễ UTC ~28 ms (độ trễ ghi log), trôi −6e-6 s/s (bỏ qua).
- `load_nav_egomotion` trả `info = {local_origin, nav_clock_offset_s}`; `meta.json` sẽ lưu `nav_clock_offset_s`.
- Chưa biết camera có bị trễ ghi log tương tự không; nếu camera gắn giờ lúc chụp còn NAV trễ 28 ms thì lệch ~0.15 m ở 20 km/h. Cùng nhóm câu hỏi với `sensor_offset`, hoãn.

**Phát hiện ngoài phạm vi:** `data.nav.load_nav_ego` (feature `tagdrive-scaffold`, dùng cho meta-action) vẫn dùng `Timestamp` có nhiễu. Ảnh hưởng nhỏ vì nội suy xuống 10 Hz, nhưng nên chuyển sang `nav_time_ns` ở một feature sau.

### Task 2.1 (2026-11-12): chỉ mục ảnh

- `convert.index_camera`: mọi JPG có tên `<sec>-<nsec>.jpg` theo thứ tự thời gian -> `frame_idx`, `t_us` (theo mốc clip), `src_name`.
- `meta.json` lưu `source_dir` (đường dẫn tuyệt đối tới clip thô). `PreparedClip.read_image` đọc `<source_dir>/CAMERA/<CAM>/<src_name>` bằng OpenCV, trả RGB.
- `data.frames.stamped_images` tách từ `FrameSource` để converter dùng chung.

### Task 2.2 (2026-11-12)

- Khoảng lỗi là `{kind, start_us, end_us}` (+ `camera` cho `camera_gap`); các mẫu lỗi liền nhau gộp thành một khoảng.
- `speed_mismatch` so tốc độ tính từ vị trí (lưới 0.1 s) với `vehicle_speed` của VEHICLE_INFO, chỉ trong phần hai log cùng phủ.

### Task 3.1 (2026-11-12)

- `convert_clip(raw_dir, out_root, cfg, cameras=None, overwrite=False)`: ghi vào `.<clip_id>.tmp` rồi đổi tên; lỗi giữa chừng thì xoá thư mục tạm. Mặc định lấy mọi camera `CAM_P_*`.
- `calibration.json` = `load_calibration_period`: intrinsics đủ mọi cảm biến, extrinsics của khoảng ngày, `sensor_offset_ms`, và quy ước chiều extrinsic (camera: vehicle -> camera; LiDAR/IMU/NAV: sensor -> vehicle).
- `meta.json` có thêm `frames` (số frame mỗi camera) và `config` (toàn bộ `PrepConfig`); design doc đã cập nhật.
- Đổi tên `load_lidar_extrinsic` -> `load_sensor_extrinsic` (đọc được NAV, IMU), sửa mọi chỗ gọi trong repo.

### Task 3.2 (2026-11-12): converter trên VF6_01

`python scripts/prep_clip.py <raw>`:

| Tiêu chí | Kết quả |
|---|---|
| Thời gian convert 8 camera | 0.1 s |
| Dung lượng clip chuẩn | 0.6 MB (ảnh dùng chung với clip thô) |
| Số dòng chỉ mục = số JPG; thời điểm khớp tên file | 8/8 camera (599–600 frame) |
| `quality.json` | 1 khoảng: `camera_gap` CAM_P_B 3.165–3.232 s (khớp 599 frame) |
| Độ lệch đồng hồ NAV | −17.972 s |

**Vì sao không nén video.** Bản đầu nén mỗi camera thành H.264 (134 s, 1375 MB). Quét CRF trên 150 frame đầu của CAM_P_F (JPG 39 MB):

| CRF | Dung lượng so với JPG | PSNR (trung vị) |
|---|---|---|
| 17 | 109% | 38.8 dB |
| 23 | 63% | 34.3 dB |
| 28 | 29% | 30.6 dB |

JPG gốc đã nén và có nhiễu cảm biến, H.264 phải tốn bit giữ cả nhiễu. Nén lại vừa mất chất lượng vừa không tiết kiệm đáng kể. NVIDIA có video vì camera của họ ghi ra video; nguồn của VF là ảnh, và loader chỉ cần 4 ảnh mỗi camera. User bỏ hẳn bước nén (2026-11-12); `prep/video.py` và test của nó đã xoá.

### Task 4.1 (2026-11-12)

- API thêm class `PreparedClip` (đọc meta, egomotion, quality, timestamps một lần; `check`, `valid_t0s`, `sample`); `load_sample` / `valid_t0s` là hàm bọc mỏng như design.
- **Lệch design (chủ ý):** `camera_gap` chỉ xét trong cửa sổ ảnh [t0 − 0.3 s, t0] của camera được yêu cầu, không xét cả cửa sổ quỹ đạo. Khoảng hở camera sau t0 không ảnh hưởng mẫu vì mẫu không dùng ảnh tương lai. `nav_poor` và `speed_mismatch` xét toàn bộ [t0 − 1.5 s, t0 + 6.4 s].
- `absolute_timestamps` là thời điểm thật của frame được chọn (µs theo mốc clip); `relative_timestamps` = `absolute_timestamps − t0` (đã đổi ngày 2026-11-17, xem bên dưới).
- `InvalidSample` nêu lý do (egomotion, camera, hoặc loại khoảng lỗi).

### Task 4.2 (2026-11-12): loader trên VF6_01

`python scripts/check_sample.py <processed> --t0 3.0 5.7 10.0`, ảnh ở `<processed>/checks/` (ngoài git):

| Tiêu chí | Kết quả |
|---|---|
| Số t0 hợp lệ (bước 0.1 s) | 197 với CAM_P_F (0.3–19.9 s), 193 với cả 8 camera |
| t0 bị loại | 0.0–0.2 s (ảnh t0 − 0.3 s trước frame đầu), 3.2–3.5 s (khoảng hở CAM_P_B). Khớp `quality.json` |
| `load_sample` ở mọi t0 hợp lệ | 197/197 (CAM_P_F), 193/193 (8 camera, 49 s cả lượt), không lỗi; quãng đi 6.4 s: 18.8–28.4 m |
| Thời gian một mẫu | 0.03 s (1 camera); 0.24 s (8 camera) |
| Ảnh tại t0 | giống hệt từng byte file JPG gốc gần nhất (`1772503938-034485066.jpg`) |
| Quỹ đạo tương lai chiếu lên CAM_P_F | nằm trên làn xe đi ở t0 = 3.0, 5.7, 10.0 s (kiểm bằng mắt) |

- NAV dài hơn camera (−7.5 s đến 52.5 s) nên quỹ đạo không giới hạn số mẫu; giới hạn là 20 s camera.

## Integration Points

- `tagdrive.data.calib`: `load_calibration_period`, `load_sensor_extrinsic`, `camera_calib_from_period` (check_sample).
- `tagdrive.data.lidar.project_to_image`: chiếu quỹ đạo lên ảnh trong `check_sample.py`.
- `tagdrive.data.loaders.image_folder.clip_date`: ngày của clip từ tên thư mục.

## Error Handling

- Config: khoá lạ -> `ValueError` nêu tên khoá.
- Converter: thiếu NAV/VEHICLE_INFO/camera -> `FileNotFoundError`; đầu ra đã có -> `FileExistsError` trừ khi `overwrite`.
- Loader: t0 không dùng được -> `InvalidSample` (lớp con của `ValueError`) kèm lý do.
- `read_image`: không đọc được JPG (clip thô bị dời) -> `FileNotFoundError` gợi ý chạy lại converter.

## Performance Considerations

- Convert VF6_01 (8 camera, 20 s): 0.1 s; chỉ đọc CSV và tên file.
- Một mẫu: 0.03 s mỗi camera; nút cổ chai là giải mã JPG 1920×1536.

## Security Notes

- Đầu ra chỉ ghi vào `VF/data/processed/`; không có network.

### Đối chiếu với `physical_ai_av` 0.2.3 (2026-11-17)

Đọc lại devkit `physical_ai_av` (đã cài trong env `tagdrive`) và `load_physical_aiavdataset`, sửa loader cho cùng hành vi:

- **Chọn frame:** frame mới nhất có thời điểm ≤ mốc yêu cầu (`searchsorted(side="right") - 1`, như `VideoReader`), thay cho frame gần nhất. Cách cũ có thể lấy frame sau t0 (rò rỉ tương lai). Trên VF6_01: 55% frame đổi (3384/6176 ở 193 t0, 8 camera); frame cũ nằm sau mốc tối đa 2.4 ms, frame mới lùi về frame trước đó (~31 ms).
- **Nội suy:** vị trí dùng cubic spline (không ngoại suy), hướng dùng slerp, thời gian tính từ mẫu đầu (như `Interpolator`). Trên VF6_01 quỹ đạo trong hệ t0 lệch bản linear tối đa 2.28 mm.
- **Khoá thời gian:** `relative_timestamps` là giây (float32) từ `camera_tmin`, như `alpamayo2`. Thêm `camera_tmin`, `ego_t0_relative`, `ego_t0_frame_idx`, `ego_history_tvals`, `ego_future_tvals`. Vẫn không thêm chiều batch.
- **Không đổi định dạng file của converter:** model (`load_physical_aiavdataset` và `traj_to_action`) chỉ đọc pose; `ax/ay/az/curvature` của egomotion PAI không có ai dùng trong luồng đang bắt chước (action space tự tính gia tốc và độ cong từ quỹ đạo).
