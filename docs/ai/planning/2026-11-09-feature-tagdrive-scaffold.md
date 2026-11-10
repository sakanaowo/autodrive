---
phase: planning
title: Project Planning & Task Breakdown
description: Thứ tự task cho scaffold tagdrive, calibration, CutInTagger trong không gian mét và adapter meta-action
---

# Project Planning & Task Breakdown

## Milestones

- [ ] M1: Package cài được, `schema` + `data` có test (task 1.1–1.3)
- [ ] M2: Calibration + LiDAR: chiếu xuống mặt đường có test, kiểm khớp trên clip thật (task 2.1–2.2)
- [ ] M3: `CutInTagger` trong không gian mét + CLI chạy đúng trên CAM_P_F thật (task 3.1–3.3)
- [ ] M4: third_party meta-action + adapter có test (task 4.1–4.2)
- [ ] M5: README, docs implementation, commit trên `dev` (task 5.1–5.2)

## Task Breakdown

Mỗi task làm theo TDD (viết test trước khi có test được), commit nhỏ trên nhánh `dev`.

### Phase 1: Foundation

- [x] **1.1 Khung package.** `pyproject.toml` (src layout, extra `[track]` = ultralytics, `[lidar]` = laspy[lazrs], `[dev]` = pytest), `src/tagdrive/__init__.py`, `tests/`, cài `pip install -e ".[dev,lidar]"` trong conda env `tagdrive`.
  Kiểm: `python -c "import tagdrive"`; `pytest` chạy (0 test). Phụ thuộc: không.
- [x] **1.2 `schema.Tag` + JSONL.** Kiểm: test schema. Phụ thuộc: 1.1.
- [x] **1.3 `data`: `EgoMotion`, `FrameSource`, `Clip`.** Kiểm: test data (độ dài mảng ego, thư mục ảnh giả có file lạ, mp4 nhỏ sinh trong test). Phụ thuộc: 1.1.

### Phase 2: Calibration

- [x] **2.1 `data.calib`: `CameraCalib`, `load_camera_calib`, `image_to_ground`.** Kiểm: test calib (JSON giả, camera tổng hợp có/không méo, điểm trên chân trời -> NaN). Phụ thuộc: 1.1.
- [x] **2.2 `data.lidar` + loader `image_folder` + `scripts/check_calib.py`.** `estimate_ground_z`, `project_to_image`; loader ghép FrameSource + calib + `ground_z`. Kiểm: test lidar + loader; E2E tay: ảnh chiếu LiDAR khớp, `ground_z` hợp lý, khoảng cách SUV lệch <= 15% so với LiDAR. Phụ thuộc: 1.3, 2.1.
  Điểm dừng: nếu chiếu lệch nhiều (quy ước extrinsics sai, `sensor_offset` thời gian đáng kể), báo user trước khi làm Phase 3.

### Phase 3: CutInTagger

- [x] **3.1 `CutInConfig` + `from_yaml` + `CutInTagger.detect` (luật mét).** Viết lại luật từ `experiments/track_cutin.py` theo `x_fwd`, `y_lat`, làm mượt trung vị. Kiểm: 9 test luật trong testing doc. Phụ thuộc: 1.2.
- [x] **3.2 `CutInTagger.track` + `__call__` + `viz`.** Import ultralytics lười; chiếu điểm giữa đáy + hai góc đáy; `lateral.png` vẽ `y_lat` với dải ±1.75 m. Kiểm: chạy thật ở 3.3. Phụ thuộc: 2.2, 3.1.
- [x] **3.3 CLI `scripts/run_cut_in.py` + `configs/cut_in.yaml`.** Ghi `tags.jsonl`, `tracks.csv`, bản sao config + `ground_z`, tùy chọn `annotated.mp4` + `lateral.png`.
  Kiểm: E2E clip thật (1 tag, ≈ 3.8/6.0/8.3 s ± 0.5, không tag nhầm). Nếu sai: ghi nhận và báo user, không chỉnh ngưỡng cho khớp riêng clip này. Phụ thuộc: 3.2.
  Kết quả: 1 tag đúng xe, không tag nhầm; mốc trễ 1.0–1.6 s so với spike (do định nghĩa biên làn, chờ mentor chốt). Xem doc implementation.

- [x] **3.4 Biên làn từ BEV (`tagdrive.lane`) + `detect(..., lane)`.** Thêm sau E2E 3.3 (mốc trễ ~1 s do giả định ego ở giữa làn). Kiểm: test BEV (điểm đất -> đúng pixel BEV), profile sơn trên BEV giả, che khung xe, làm mượt + quay về mặc định, `detect` với biên lệch; E2E: enter/end trong ±0.5 s so với spike, vẫn 1 tag, không tag nhầm. Phụ thuộc: 3.3.
  Kết quả: 1 tag, enter +0.30 s, end +0.47 s (đạt); start +1.0 s (ngưỡng "tiến lại gần" tự đặt).

- [x] **3.5 Quyết định user: start theo paper (vận tốc ngang), TTC; chỉ ô tô (xe máy chưa tính).** Kiểm: test start/TTC/lớp mặc định; E2E chỉ ô tô.
- [x] **3.6 Luồng đánh giá (`tagdrive.evaluate`, `eval_tags.py`, `make_label_video.py`).** User gán nhãn clip mentor (2026-11-10): start 3.0, đầu xe chạm biên 4.77 (`touch_s`, khác định nghĩa `enter_s`), nhập hẳn 7.80.
  Kết quả: TP 1 / FP 0 / FN 0, tIoU 0.61, d_start −2.10 s, d_end +0.97 s. Mới 1 nhãn dương tính, chưa phải precision/recall có ý nghĩa.

### Phase 4: Meta-action

- [x] **4.1 Copy third_party.** `processor/common.py`, `processor/{longitudinal,lateral}/*`, `utils/constant.py` từ `alpamayo-coc-autolabeler@4dda809`; trích `clean_*_segments` + helper sang `meta_action/cleaning.py`; `NOTICE.md`. Kiểm: test import độc lập (không kéo trajdata). Phụ thuộc: 1.1.
- [x] **4.2 Adapter `run_meta_action`.** Kiểm: test phanh mạnh, rẽ trái, khoảng thời gian tag. Phụ thuộc: 1.2, 1.3, 4.1.
- [x] **4.3 (thêm 2026-11-10) Quỹ đạo ego từ NAV + `scripts/run_meta_action.py`.** Kéo một phần feature `vf_clip` lên trước để chạy meta-action trên clip thật. Kiểm: test NAV (10Hz, hướng Bắc/Đông, unwrap, ngoài vùng phủ -> lỗi), loader có ego; E2E clip mentor.
- [x] **3.7 (thêm 2026-11-10) Khung chạm mép dưới ảnh không có vị trí mặt đất** (nắp capô ego).

### Phase 5: Integration & Polish

- [ ] **5.1 README + doc implementation.** Cách cài env, chạy hai CLI, kết quả E2E thật, `ground_z`, khác biệt so với spike pixel. Phụ thuộc: 3.3, 4.2.
- [ ] **5.2 Kiểm tra cuối.** `pytest -q`, `ai-devkit lint --feature tagdrive-scaffold`, `git status` sạch (không lọt data/media). Hỏi user trước khi push `dev`. Phụ thuộc: tất cả.

## Dependencies

- 1.1 -> mọi task. Phase 4 độc lập với Phase 2–3 (làm 2–3 trước vì mentor ưu tiên class cut-in).
- 2.2 và 3.3 cần `../data/<clip>/` (có trên PC, không có trên laptop).
- Không phụ thuộc mạng ngoài, trừ cài laspy/lazrs và lần đầu tải `yolo11s.pt` (đã có trong `experiments/`).

## Timeline & Estimates

- Phase 1: ~1 giờ. Phase 2: ~1.5 giờ (rủi ro nhất). Phase 3: ~1.5 giờ. Phase 4: ~1 giờ. Phase 5: ~30 phút.

## Risks & Mitigation

- **Quy ước extrinsics hiểu sai hoặc gốc hệ xe không rõ độ cao**: `check_calib.py` chiếu LiDAR lên ảnh bắt sớm ở 2.2; `ground_z` lấy từ LiDAR thay vì đoán.
- **Méo ống kính mạnh (k1 = −0.49)** làm điểm gần mép ảnh chiếu sai: test có méo ở 2.1; với cut-in, xe thường gần giữa ảnh nên ít ảnh hưởng.
- **Đường không phẳng / xe nghiêng khi phanh** làm khoảng cách xa sai: giới hạn `max_fwd_m = 25`; so với LiDAR ở 2.2.
- **Đáy khung không phải điểm chạm đất** (khung bị che, xe tải cao): làm mượt + dùng hai góc đáy; ghi nhận nếu E2E sai.
- **E2E tag nhầm** (20 s, nhiều xe): ghi nhận thay vì ép tham số khớp; đây là thông tin cho mentor.
- **Code third_party còn import ẩn** (lane, trajdata): test import độc lập ở 4.1.
- **ultralytics AGPL**: chỉ ở extra `[track]`, import lười.

## Resources Needed

- Conda env `tagdrive` (đã có torch CUDA, ultralytics, pandas, pyyaml; cần thêm pytest, matplotlib, laspy, lazrs nếu thiếu).
- RTX 3060 cho E2E; test đơn vị chạy CPU.
