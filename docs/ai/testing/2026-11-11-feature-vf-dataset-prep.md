---
phase: testing
title: Testing Strategy
description: Test converter và loader mẫu train cho data VF
---

# Testing Strategy

## Test Coverage Goals

- Unit test cho mọi hàm thuần trong `tagdrive.prep` (biến đổi toạ độ, nội suy, phát hiện khoảng lỗi, kiểm tra cửa sổ).
- Integration test: convert một clip tổng hợp nhỏ rồi `load_sample` trên đó, không cần data mentor.
- E2E trên VF6_01: chạy tay, đối chiếu Success Criteria của requirements. Không đưa vào `pytest` vì data không có trong git.
- Mục tiêu coverage: 100% code mới trong `tagdrive.prep`, trừ CLI.

## Unit Tests

### prep.egomotion

- [x] `geodetic_to_enu` tại gốc cho (0, 0, 0); dời 0.001° vĩ độ cho y ≈ 110.7 m (ở vĩ độ 21°), x ≈ 0.
- [x] `nav_attitude`: Heading 0° (bắc) cho trục x xe trùng +y ENU; Heading 90° cho +x ENU; Heading 359° và 1° cho yaw liên tục.
- [x] Pitch dương làm mũi xe chúc lên (+z), roll dương theo quy ước đã xác minh (test ghi rõ quy ước).
- [x] `apply_mount` với extrinsic NAV của VF6_01: pose gốc xe thấp hơn pose NAV 0.579 m khi xe nằm ngang.
- [x] `interpolate` giữa hai mẫu: vị trí tuyến tính, hướng là slerp (góc giữa = trung bình); t ngoài khoảng ném lỗi.
- [x] `load_nav_egomotion`: thời gian từ `GPSTime` (Timestamp có nhiễu ±10 ms -> bước đều 10 ms), giữ căn theo đồng hồ host, `nav_clock_offset_s` ≈ −18 s + trễ.
- [x] `load_nav_egomotion`: schema cột, `t_us` int64 có giá trị âm, dòng không theo thứ tự được sắp xếp, đi về đông -> tốc độ đúng và trục x xe trùng hướng đông, z = −0.579 m.

### prep.quality

- [x] `camera_gaps`: chuỗi timestamp đều 33 ms không có lỗi; thiếu 1 frame cho đúng 1 khoảng bao hai frame kề.
- [x] Jitter 29.5–36.9 ms (như VF6_01) không bị báo lỗi với hệ số 1.5.
- [x] `nav_poor`: std vượt ngưỡng ở một đoạn cho đúng khoảng đó; các đoạn sát nhau được gộp.
- [x] `speed_mismatch`: lệch ngắn hơn thời gian tối thiểu không báo; lệch kéo dài thì báo.
- [x] `overlaps`: chạm biên, nằm trong, ngoài; `camera_gap` của camera khác không tính.

### prep.sample

- [x] Quỹ đạo thẳng đều: `ego_history_xyz[-1]` = (0, 0, 0), `ego_history_rot[-1]` = I, tương lai nằm trên trục +x với khoảng cách = v·t.
- [x] Quỹ đạo quay đều: hướng tương lai khớp góc quay giải tích.
- [x] Shape và khoá khớp bảng trong design; ảnh là frame mới nhất không sau t0 − 0.3, −0.2, −0.1, 0 s; `relative_timestamps` là giây từ `camera_tmin` (2026-11-17).
- [x] t0 sát đầu/cuối, hoặc cửa sổ chạm khoảng lỗi, ném `InvalidSample`.
- [x] `camera_gap` chỉ loại t0 khi chạm cửa sổ ảnh của camera được yêu cầu; khoảng hở nằm sau t0 không loại (lệch design có chủ ý, xem implementation doc).
- [x] `nav_poor` trong cửa sổ quỹ đạo tương lai loại t0.
- [x] Ảnh lấy đúng frame gần thời điểm yêu cầu nhất (mỗi frame tổng hợp có độ sáng riêng).
- [x] Clip thô bị dời -> `FileNotFoundError` gợi ý chạy lại converter.
- [x] `valid_t0s` chỉ trả t0 mà `load_sample` chấp nhận.

## Integration Tests

- [x] Clip tổng hợp (2 camera, 3 s ảnh nhỏ 64×48, NAV CSV xe đi thẳng về hướng đông, calibration giả) -> `convert_clip` -> đủ file, `meta.json` hợp lệ (có `source_dir`, `frames`), không chép ảnh hay mp4 nào.
- [x] Chỉ mục camera: đúng số dòng, `frame_idx` liên tục, `t_us` tăng dần bắt đầu từ 0, mọi `src_name` trỏ tới JPG có thật.
- [x] Trên clip đó, `load_sample` tại t0 giữa clip cho quỹ đạo tương lai đúng hướng +x.
- [x] Clip tổng hợp thiếu 1 frame ở một camera -> `quality.json` có 1 `camera_gap`; t0 qua chỗ đó bị loại chỉ khi yêu cầu camera đó.
- [x] Convert lỗi giữa chừng không để lại thư mục clip dở.
- [x] Tốc độ bánh xe lệch quỹ đạo (50 km/h so với 36 km/h) -> `speed_mismatch`.
- [x] Chọn tập con camera; đầu ra đã có thì cần `overwrite`.
- [x] `load_calibration_period` gom đúng khoảng ngày, intrinsics, `sensor_offset_ms`.

## End-to-End Tests

Chạy tay trên VF6_01 (`scripts/prep_clip.py`, `scripts/check_sample.py`):
- [x] Số dòng chỉ mục mỗi camera = số JPG, thời điểm khớp tên file (8/8 camera).
- [x] Ảnh `load_sample` trả về tại t0 giống hệt từng byte JPG gốc mới nhất không sau t0 (trước 2026-11-17: gần nhất).
- [x] Tốc độ từ egomotion lệch VEHICLE_INFO < 0.3 m/s ở ≥ 95% thời gian (100%, task 1.3).
- [x] Trục x hệ xe trùng hướng vận tốc khi xe đi thẳng (sai < 1°): kiểm chứng quy ước góc và chiều extrinsic NAV (trung vị 0.00°, task 1.3).
- [x] Dấu yaw rate, pitch, roll khớp VEHICLE_INFO và gia tốc NAV (task 1.3).
- [x] Ảnh chiếu quỹ đạo tương lai lên `CAM_P_F` ở t0 = 3.0, 5.7, 10.0 s nằm trên làn xe đi.
- [x] `load_sample` chạy ở mọi t0 trong `valid_t0s` (197/197 với CAM_P_F, 193/193 với 8 camera); t0 bị loại (0.0–0.2 s, 3.2–3.5 s) khớp `quality.json`.
- [x] Ghi lại thời gian convert (0.1 s), dung lượng đầu ra (0.6 MB), thời gian `load_sample` (0.03 s mỗi camera, 0.24 s 8 camera).
- [x] Hồi quy: `pytest` toàn bộ test cũ của `tagdrive` vẫn xanh (124 test).

## Test Data

- Fixture tổng hợp sinh trong `tests/helpers.py` (ảnh nhỏ có số frame vẽ lên, NAV CSV cùng tên cột thật, calibration JSON tối thiểu). Không dùng ảnh thật của mentor.

## Test Reporting & Coverage

- `pytest --cov=tagdrive.prep --cov-report=term-missing` (đã cài `pytest-cov` 2026-11-12).
- Kết quả 2026-11-12: 124 test qua; coverage `tagdrive.prep` 100%.
- Kết quả E2E (số liệu, ảnh chiếu quỹ đạo) ghi vào implementation doc và timeline; ảnh chiếu không đưa vào git vì là data mentor.

## Manual Testing

- Xem ảnh chiếu quỹ đạo (`checks/sample_<t0>s.png`) và dải 4 frame mỗi mẫu (`checks/frames_<t0>s.png`).

## Performance Testing

- Đo theo Non-Functional Requirements của design: convert < 5 phút/clip, `load_sample` 1 camera < 0.5 s.

## Bug Tracking

- Lỗi ghi vào implementation doc của feature; quyết định sửa quy ước (góc, extrinsic) ghi vào timeline kèm lý do.
