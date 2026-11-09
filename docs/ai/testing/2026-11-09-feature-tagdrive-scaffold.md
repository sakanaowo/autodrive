---
phase: testing
title: Testing Strategy
description: Test cho schema, luật cut-in, adapter meta-action và chạy thử trên video mẫu
---

# Testing Strategy

## Test Coverage Goals

- Unit test cho toàn bộ code mới trong `schema`, `data`, `taggers.cut_in.detect`, `taggers.meta_action` (không cần GPU).
- `CutInTagger.track` và `viz` kiểm bằng chạy thật trên video mẫu (không unit test model).
- Không test lại logic third_party ngoài phạm vi adapter gọi tới.

## Unit Tests

### schema

- [ ] Ghi rồi đọc lại JSONL cho ra danh sách `Tag` bằng nhau (gồm `attributes` lồng).
- [ ] Đọc file rỗng trả `[]`.

### data

- [ ] `video_only.load` trả `Clip` với `clip_id` = tên file, `ego is None`, giữ `crop`.
- [ ] `FrameSource` trên thư mục ảnh giả (`<sec>-<nsec>.jpg` + một file `.txt` lạ): sort đúng theo timestamp, `timestamps()[0] == 0`, bỏ file không đúng mẫu, `t0_epoch` đúng.
- [ ] `FrameSource` trên mp4 nhỏ sinh trong test: số frame và `timestamps()` = i / fps.
- [ ] `image_folder.load` lấy `clip_id` từ thư mục clip cha của `CAMERA/`.
- [ ] `EgoMotion` báo lỗi khi các mảng khác độ dài.

### taggers.cut_in.detect (quỹ đạo khung giả)

- [ ] Xe đi từ ngoài phải vào trong vùng và ở lại -> đúng 1 tag, `side == "right"`, `start <= enter <= end`.
- [ ] Xe chạy sẵn trong vùng từ đầu -> không tag.
- [ ] Xe chạm mép vùng < `min_in_s` giây rồi ra -> không tag.
- [ ] Cùng quỹ đạo lấy mẫu ở 25fps và 30fps cho cùng kết quả (ngưỡng theo giây).
- [ ] Xe ở xa (y2 < y_min) trôi vào giữa ảnh -> không tag.
- [ ] Bảng tracks rỗng -> `[]`.
- [ ] `CutInConfig` đọc đúng từ YAML.

### taggers.meta_action

- [ ] Quỹ đạo 10Hz chạy đều 10 m/s rồi phanh mạnh -> có tag `ego.long.*deceleration*` phủ khoảng phanh.
- [ ] Đi thẳng rồi rẽ trái (heading tăng dần) -> có tag `ego.lat.*left*`.
- [ ] Tag có `start_s < end_s` và nằm trong `[t0, t_end]`.

## Integration Tests

- [ ] `third_party` import được độc lập (không kéo trajdata).
- [ ] `run_meta_action` chạy hết chuỗi segment -> classify -> clean không lỗi trên quỹ đạo giả.

## End-to-End Tests

- [ ] `scripts/run_cut_in.py temp/sample_data_1.mp4 --config configs/cut_in/sample_data_1.yaml --viz` -> đúng 1 tag `cut_in`, mốc 0.8 / 2.28 / 3.84 s (lệch <= 1 frame = 0.04 s); có `tracks.csv`, `annotated.mp4`, `lateral.png`.
- [ ] `scripts/run_cut_in.py data/<clip>/CAMERA/CAM_P_F --config configs/cut_in/vf6_cam_p_f.yaml --viz` -> đúng 1 tag `cut_in`, start ≈ 3.8 s, enter ≈ 6.0 s, end ≈ 8.3 s (lệch <= 0.5 s), không tag nhầm trong 20 s.

## Test Data

- Quỹ đạo khung và quỹ đạo ego được sinh trong fixture (numpy), không dùng file data mentor.
- Video mẫu `../temp/sample_data_1.mp4` và clip thật `../data/<clip>/` chỉ dùng cho E2E chạy tay, không đưa vào repo.

## Test Reporting & Coverage

- `pytest -q` (+ `pytest --cov=tagdrive` nếu cài pytest-cov).
- Ghi kết quả E2E vào doc implementation.

## Manual Testing

- Xem `annotated.mp4`: SUV đen giữ một ID, khung đỏ khi bị tag.

## Performance Testing

- Không áp dụng cho feature này.

## Bug Tracking

- Ghi lỗi/khác biệt so với spike vào doc implementation.
