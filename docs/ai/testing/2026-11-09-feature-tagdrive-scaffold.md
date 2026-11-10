---
phase: testing
title: Testing Strategy
description: Test cho schema, data, chiếu xuống mặt đường, luật cut-in trong không gian mét, adapter meta-action và chạy thật trên clip mentor
---

# Testing Strategy

## Test Coverage Goals

- Unit test cho toàn bộ code mới trong `schema`, `data` (gồm `calib`, `lidar`), `taggers.cut_in.detect`, `taggers.meta_action` (không cần GPU, không cần data mentor).
- `CutInTagger.track`, `viz`, `check_calib.py` kiểm bằng chạy thật trên clip mentor (không unit test model).
- Không test lại logic third_party ngoài phạm vi adapter gọi tới.

## Unit Tests

### schema

- [x] Ghi rồi đọc lại JSONL cho ra danh sách `Tag` bằng nhau (gồm `attributes` lồng).
- [x] Đọc file rỗng trả `[]`.

### data

- [x] `FrameSource` trên thư mục ảnh giả (`<sec>-<nsec>.jpg` + một file `.txt` lạ): sort đúng theo timestamp, `timestamps()[0] == 0`, bỏ file không đúng mẫu, `t0_epoch` đúng.
- [x] `FrameSource` trên mp4 nhỏ sinh trong test: số frame và `timestamps()` = i / fps.
- [x] `image_folder.load` lấy `clip_id` từ tên thư mục clip, ngày từ tiền tố `YYYYMMDD`, `ego is None`.
- [x] `EgoMotion` báo lỗi khi các mảng khác độ dài.

### data.calib (camera tổng hợp, không méo)

- [x] `load_camera_calib` trên JSON giả cùng cấu trúc file mentor: lấy đúng K, dist, chọn đúng period extrinsics theo ngày; báo lỗi khi không có period nào khớp.
- [x] Camera đặt ở (1, 0, 1.8) nhìn +x, `ground_z = 0`: chiếu điểm đất (11, 0, 0) và (11, 1.75, 0) lên ảnh rồi `image_to_ground` lấy lại đúng (sai <= 1 cm).
- [x] Điểm ảnh ở trên đường chân trời -> NaN.
- [x] Có méo (k1 âm): điểm đất -> `cv2.projectPoints` (có méo) -> `image_to_ground` vẫn lấy lại đúng (sai <= 5 cm).
- [x] Biên `valid_to` không tính (khoảng `[valid_from, valid_to)`); camera không phải `CAM_P_*` (fisheye `CAM_F_*`) báo lỗi.

### data.lidar

- [x] `estimate_ground_z` trên đám điểm giả (mặt phẳng z = −0.3 + vài điểm xe cao hơn) trả ≈ −0.3.
- [x] `project_to_image` chiếu điểm phía sau camera bị loại.
- [x] Đọc/ghi `.laz` vòng + đổi cảm biến -> xe; `load_lidar_extrinsic` theo ngày; ước lượng `ground_z` báo lỗi khi không có điểm quanh xe; loader ước lượng `ground_z` từ nhiều sweep; tên thư mục không có tiền tố ngày -> lỗi.
- [x] `FrameSource.nearest(t)` trả frame gần nhất.

### taggers.cut_in.detect (quỹ đạo mét giả)

- [x] Xe phía trước 15 m, `y_lat` đi từ −4 m về 0 rồi ở lại -> đúng 1 tag, `side == "right"`, `start <= enter <= end`.
- [x] Xe chạy sẵn trong làn từ đầu -> không tag.
- [x] Xe lấn vào làn < `min_in_s` giây rồi ra -> không tag.
- [x] Xe vào làn nhưng ở xa hơn `max_fwd_m` -> không tag.
- [x] Xe ở làn bên chạy song song (|y_lat| ≈ 3.5 m suốt clip) -> không tag.
- [x] Nhiễu ±0.3 m trên `y_lat` của xe ở làn bên không sinh tag (kiểm làm mượt).
- [x] Cùng quỹ đạo lấy mẫu ở 25fps và 30fps cho cùng kết quả (ngưỡng theo giây).
- [x] Bảng tracks rỗng -> `[]`.
- [x] `CutInConfig` đọc đúng từ YAML.
- [x] Xe vào từ trái -> `side == "left"`; mỗi track xét riêng (track làn bên không bị tag).
- [x] Mốc start = lúc bắt đầu dịch ngang (1.0 s trên quỹ đạo giả); xe xuất hiện khi đang dịch sẵn -> start = frame đầu, `start_observed = False`; trôi chậm 0.1 m/s không tính là start.
- [x] `min_ttc_s` = x / vận tốc tiếp cận (xe lại gần 3 m/s); không lại gần -> `None` (test bắt được lỗi: trung vị trượt làm phẳng đuôi track, nên vận tốc phải tính từ x thô).
- [x] Lớp mặc định chỉ car/bus/truck (xe máy chưa tính, user chốt 2026-11-09).
- [x] Khung chớp mỗi 4 frame sau khi vào làn không làm mất tag (kiểm đột biến: tắt làm mượt thì test fail).

### lane (BEV, ảnh giả)

- [x] Điểm đất camera nhìn thấy hiện đúng chỗ trên BEV (sai <= 0.1 m).
- [x] Profile sơn có đỉnh ở đúng vạch giả +1.1 m, +4.2 m (tâm đoạn phẳng, không phải cột đầu: lỗi đã bắt được và sửa).
- [x] Cột bị xe che không tính là sơn; mặt nạ khung xe che đúng pixel đất.
- [x] Làm mượt bỏ ngoại lai; biên phải = vạch trái − bề rộng làn; quá ít frame có sơn -> ±1.75 m; không thấy vạch kế tiếp -> bề rộng 3.5 m.
- [x] `detect(..., lane)`: biên phải −2.1 m làm enter/end/start sớm hơn đúng như tính tay.

### evaluate

- [x] tIoU; khớp hoàn hảo; FP/FN khi không chồng lấn; một nhãn chỉ khớp một dự đoán (tIoU cao nhất); chồng lấn dưới ngưỡng không khớp; khác tag/clip không khớp.
- [x] Lệch mốc = dự đoán − nhãn (start, end, enter nếu cả hai có); P/R = None khi không có gì để tính.
- [x] Đọc nhãn YAML (thuộc tính phụ vào `attributes`, `source = "human"`); `end_s < start_s` báo lỗi.
- [x] `eval_tags.py` chạy hết chuỗi với nhãn giả (scratchpad, không phải nhãn thật): 1 TP, 1 FP, 1 FN, in lệch mốc.
- [ ] Đánh giá thật trên clip mentor: chờ user gán nhãn `data/labels/<clip>.yaml`.

### taggers.meta_action

- [x] Quỹ đạo 10Hz chạy đều 10 m/s rồi phanh mạnh -> có tag `ego.long.strong_deceleration` phủ khoảng phanh (±0.5 s).
- [x] Đi thẳng rồi rẽ trái (heading tăng dần) -> có tag `ego.lat.*left*` bắt đầu gần lúc rẽ.
- [x] Tag có `start_s < end_s`, nằm trong `[t0, t_end]`, lệch theo `t0`; có cả hai kênh dọc/ngang; quỹ đạo không phải 10Hz -> lỗi.

### data.nav

- [x] NAV 100Hz -> EgoMotion 10Hz trên đúng cửa sổ; đi hướng Bắc -> tăng y, heading pi/2; hướng Đông -> heading 0; heading rung quanh hướng Bắc không nhảy 2pi; cửa sổ ngoài vùng phủ NAV -> lỗi.
- [x] Loader `image_folder` đọc ego từ `OTHERS/NAV` theo đúng khoảng thời gian ảnh.

### taggers.cut_in.track + viz (model giả, không GPU)

- [x] Box pixel của xe giả -> cột `x_fwd`, `y_lat`, `y_lat_l`, `y_lat_r` đúng (sai <= 2 cm).
- [x] Chỉ hỏi model các lớp trong config (`classes` -> id COCO), `persist=True`, đúng tracker.
- [x] `tagger(clip)` cho 1 tag cut-in từ model giả; frame không có track id bị bỏ qua.
- [x] `plot_lateral` ghi được file ảnh.
- [x] Khung có đáy chạm mép dưới ảnh (vd nắp capô ego) không có vị trí mặt đất (NaN, `cut_bottom`).

## Integration Tests

- [x] `third_party` import được độc lập (không kéo trajdata, torch).
- [x] `run_meta_action` chạy hết chuỗi segment -> classify -> clean không lỗi trên quỹ đạo giả.
- [x] E2E `run_meta_action.py` trên clip mentor: GentleDeceleration 0.0–6.5 s (5.5 -> 2.2 m/s), GentleAcceleration 6.5–10.5 s, MaintainSpeed 10.5–19.9 s; kênh ngang GoStraight, SteerRight 5.7–6.7 s (chỉ ~1.5°).

## End-to-End Tests (chạy tay trên PC)

- [x] `scripts/check_calib.py data/<clip> --camera CAM_P_F`: in `ground_z` hợp lý (âm, khoảng −0.2..−0.6 m nếu gốc hệ xe ở trục bánh), ảnh chiếu LiDAR khớp xe và mép đường khi xem bằng mắt.
- [x] Khoảng cách tới SUV đen chiếu từ đáy khung lệch <= 15% so với trung vị khoảng cách điểm LiDAR rơi trong khung (ở 2–3 thời điểm).
- [ ] `scripts/run_cut_in.py data/<clip> --camera CAM_P_F --config configs/cut_in.yaml --viz` -> đúng 1 tag `cut_in`, start ≈ 3.8 s, enter ≈ 6.0 s, end ≈ 8.3 s (lệch <= 0.5 s), không tag nhầm trong 20 s; có `tracks.csv`, `annotated.mp4`, `lateral.png`.
  - Kết quả 2026-11-09: **1 tag** (id 20, từ phải), không tag nhầm, có đủ file output. Mốc **chưa đạt**: start 4.97 / enter 7.03 / end 9.87 s, trễ 1.0–1.6 s so với mốc spike. Nguyên nhân: vùng làn pixel của spike chiếu xuống đất rộng 3.6 m ở 5.6 m và 5.75 m ở 31 m, biên phải ở −2.5..−3.2 m (luật mét: −1.75 m), nên spike coi là "vào làn" sớm hơn. Mốc spike không phải ground truth; cần mentor chốt định nghĩa thời điểm cut-in.
  - Sau task 3.4 (biên làn từ vạch sơn: trái +1.14, phải −1.94, rộng 3.07 m): 1 tag, start 4.80 / enter 6.30 / end 8.77 s. **enter (+0.30) và end (+0.47) đạt ±0.5 s**; start +1.0 s (vùng "tiến lại gần" là ngưỡng tự đặt ở cả hai cách, không có định nghĩa chuẩn).
  - Sau khi thêm xe máy + start theo paper + TTC: 108 track, **2 tag**: SUV (id 64) start 0.90 (`start_observed = False`, đã dịch vào từ lúc xuất hiện ở mép phải) / enter 6.34 / end 8.80 s, min TTC 3.17 s; xe máy (id 131) vượt bên trái rồi lách vào giữa làn ego ở 10–20 m, start 4.20 / enter 4.70 / end 5.27 s, conf 0.56, không TTC (đang đi xa). Xem frame: cả hai là cut-in theo định nghĩa của user.
  - User chốt chưa tính xe máy -> chạy lại chỉ car/bus/truck: **1 tag** SUV (id 20) start 0.90 (`start_observed = False`) / enter 6.30 / end 8.77 s, min TTC 3.17 s.

## Test Data

- Quỹ đạo mét, camera tổng hợp, JSON calibration giả và đám điểm giả được sinh trong fixture (numpy), không dùng file data mentor.
- Clip thật `../data/<clip>/` chỉ dùng cho E2E chạy tay, không đưa vào repo, không có trên laptop.

## Test Reporting & Coverage

- `pytest -q` (+ `pytest --cov=tagdrive` nếu cài pytest-cov).
- Ghi kết quả E2E (gồm `ground_z` đã dùng) vào doc implementation.

## Manual Testing

- Xem `annotated.mp4`: SUV đen giữ một ID, khung đỏ khi bị tag.
- Xem `lateral.png`: đường `y_lat` của SUV cắt vào dải ±1.75 m đúng lúc trên video.

## Performance Testing

- Không áp dụng cho feature này.

## Bug Tracking

- Ghi lỗi/khác biệt so với spike pixel vào doc implementation.
