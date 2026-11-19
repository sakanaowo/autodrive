---
phase: planning
title: Project Planning & Task Breakdown
description: Thứ tự task cho converter clip VF -> clip chuẩn và loader mẫu train theo t0
---

# Project Planning & Task Breakdown

## Trạng thái

- 2026-11-11: tạm dừng sau M1 để học dữ liệu giai đoạn 0 (note vault `Alpamayo - Chuẩn bị dữ liệu và áp dụng cho data VF`, mục 1.1 và 5.1). Egomotion (task 1.2–1.3) dùng chung cho giai đoạn 0: meta-action và vận tốc là gợi ý cho VLM teacher.
- 2026-11-12: **tiếp tục** (user). Mentor chưa họp, buổi họp dời sang thứ Sáu 13/11 với chủ đề pipeline tiền xử lý data cho mẫu train và cách áp dụng trên project. Làm hết Phase 2–5 hôm nay; ảnh kiểm tra của task 4.2 dùng làm hình minh hoạ cho buổi họp.
- 2026-11-12 (chiều): user bỏ hẳn việc nén ảnh thành video (lý do ở requirements, mục quyết định). Task 2.1 làm lại thành chỉ mục JPG; 3.2 hết bị chặn.

- 2026-11-17: đối chiếu với `physical_ai_av` (chọn frame ≤ mốc, cubic spline + slerp, khoá thời gian như `alpamayo2`); 125 test qua. Chưa commit.

## Việc để sau (ghi 2026-11-18, không chặn feature này)

- [ ] `scripts/run_meta_action.py` và `experiments/coc_vf_probe.py` vẫn đọc NAV thô theo cột `Timestamp` (nhiễu ±10 ms) qua `tagdrive.data.nav`, chưa dùng egomotion của `tagdrive.prep` (theo `GPSTime`).
- [ ] `experiments/coc_vf_probe.py` chọn ảnh gần nhất (`front.nearest`), chưa theo quy tắc "frame mới nhất không sau mốc" như loader.
- [ ] Mẫu chưa có `camera_indices` (cần bảng ứng 8 camera VF với số camera của Alpamayo 2, làm ở feature ghép B + C).
- [ ] Clip `20260228_1251_VF6_01` chưa convert được vì thư mục clip không có calibration; mentor xác nhận (2026-11-18) dùng chung calibration của clip 03/03, chỉ cần chép sang rồi convert. Làm ở task 3.0 của feature `vf-coc-pipeline` (clip đã đủ 8 camera từ 2026-11-19).
- [ ] Doc planning của `tagdrive-scaffold` chưa tick milestone dù code đã xong trên `dev`.

## Milestones

- [x] M1: Egomotion 3D đúng quy ước, kiểm trên VF6_01 (task 1.1–1.3). **Điểm dừng**: chiều extrinsic NAV và quy ước góc phải được test E2E xác nhận trước khi đi tiếp.
- [x] M2: Chỉ mục ảnh + quality có test (task 2.1–2.2)
- [x] M3: Converter chạy hết VF6_01, đạt các tiêu chí E2E về chỉ mục ảnh, tốc độ, quality (task 3.1–3.2)
- [x] M4: Loader `load_sample` + ảnh chiếu quỹ đạo đúng làn (task 4.1–4.2)
- [x] M5: Đo hiệu năng, docs implementation, kiểm tra cuối (task 5.1–5.2)

## Task Breakdown

Mỗi task làm theo TDD trên nhánh `feature-vf-dataset-prep`. Không tự commit: hết mỗi task để working tree cho user đọc, user đồng ý mới commit.

### Phase 1: Egomotion

- [x] **1.1 Khung `tagdrive.prep` + extra `prep`.** `pyproject.toml` thêm `prep = ["scipy", "pyarrow"]`; cài trong env `tagdrive`; `prep/__init__.py`, `prep/config.py` + `configs/prep.yaml` (ngưỡng chất lượng).
  Kiểm: `import tagdrive.prep`; test đọc config. Phụ thuộc: không.
- [x] **1.2 `prep/egomotion.py`.** `geodetic_to_enu`, `nav_attitude`, `apply_mount`, `interpolate`, `load_nav_egomotion(nav_csv, calib, t_origin)` -> DataFrame theo schema `egomotion.parquet`.
  Kiểm: unit test mục "prep.egomotion" của testing doc. Phụ thuộc: 1.1.
- [x] **1.3 Xác minh quy ước trên VF6_01** (script tạm trong `experiments/`, không ghi data ra ngoài `VF/data/`).
  Kiểm (E2E testing doc): trục x xe trùng hướng `Ve, Vn` khi đi thẳng (< 1°); tốc độ từ vị trí khớp VEHICLE_INFO (< 0.3 m/s, ≥ 95%); pose xe thấp hơn NAV 0.579 m.
  Nếu lệch: thử chiều extrinsic ngược lại và thứ tự quay khác, ghi kết quả vào implementation doc; không phân định được thì báo user để hỏi mentor. Phụ thuộc: 1.2.
  Kết quả: mọi quy ước đúng; thêm việc đổi thời gian NAV sang `GPSTime` (Timestamp có nhiễu ±10 ms). Chi tiết ở implementation doc.

### Phase 2: Chỉ mục ảnh và chất lượng

- [x] **2.1 Chỉ mục ảnh.** `convert.index_camera`: JPG theo thứ tự thời gian -> `timestamps.parquet` (`frame_idx`, `t_us`, `src_name`); `PreparedClip.read_image` đọc JPG gốc qua `source_dir`.
  Kiểm: test chỉ mục và đọc ảnh trong "prep.convert", "prep.sample". Phụ thuộc: 1.1.
  Bản đầu (2026-11-11) nén H.264 (`prep/video.py`); bỏ 2026-11-12, lý do ở requirements.
- [x] **2.2 `prep/quality.py`.** `camera_gaps`, `nav_poor`, `speed_mismatch`, `overlaps`; ngưỡng từ `configs/prep.yaml` (đơn vị `*_std`: m và độ, xem requirements).
  Kiểm: unit test "prep.quality". Phụ thuộc: 1.1.

### Phase 3: Converter

- [x] **3.1 `prep/convert.py` + `scripts/prep_clip.py`.** Đọc clip thô, chọn calibration theo ngày (`data.calib`), gọi 1.2, 2.1, 2.2, ghi `meta.json`, `calibration.json`; ghi vào thư mục tạm rồi đổi tên.
  Kiểm: integration test với clip tổng hợp (đủ file, thiếu frame -> 1 `camera_gap`, lỗi giữa chừng không để lại thư mục dở). Phụ thuộc: 1.2, 2.1, 2.2.
- [x] **3.2 E2E converter trên VF6_01** -> `VF/data/processed/`.
  Kiểm: số dòng chỉ mục = số JPG; ảnh loader trả về giống hệt JPG gốc; tốc độ khớp VEHICLE_INFO; ghi thời gian convert và dung lượng. Phụ thuộc: 1.3, 3.1.
  Kết quả: 0.1 s, 0.6 MB, chỉ mục khớp 8/8 camera. Chi tiết ở implementation doc.

### Phase 4: Loader

- [x] **4.1 `prep/sample.py`: `load_sample`, `valid_t0s`, `InvalidSample`.**
  Kiểm: unit test "prep.sample" (thẳng đều, quay đều, shape/khoá, biên, khoảng lỗi) + integration test trên clip tổng hợp. Phụ thuộc: 1.2, 2.1, 2.2.
- [x] **4.2 `scripts/check_sample.py` + E2E loader trên VF6_01.** Chiếu quỹ đạo tương lai lên `CAM_P_F` bằng `data.calib` (ảnh lưu ở `VF/data/processed/<clip>/checks/`, không vào git).
  Kiểm: ảnh ở t0 = 3, 6, 10 s nằm trên làn xe đi (user xem); mọi t0 trong `valid_t0s` chạy được; t0 bị loại khớp `quality.json`; đo thời gian `load_sample`. Phụ thuộc: 3.2, 4.1.

### Phase 5: Hoàn thiện

- [x] **5.1 Docs implementation + README.** Cách chạy hai CLI, số liệu E2E, quy ước đã xác minh. Ghi kết quả vào timeline. Phụ thuộc: 4.2.
- [x] **5.2 Kiểm tra cuối.** (2026-11-12: 124 test qua, lint qua; chờ user review trước commit.) `pytest -q` (cả test cũ), `ai-devkit lint --feature vf-dataset-prep`, `git status` không lọt data/media. Hỏi user trước khi commit và push. Phụ thuộc: tất cả.

## Truy vết testing -> task

| Nhóm test (testing doc) | Task |
|---|---|
| Unit prep.egomotion | 1.2 |
| Unit prep.quality | 2.2 |
| Unit prep.sample | 4.1 |
| Integration (clip tổng hợp, chỉ mục ảnh) | 2.1, 3.1, 4.1 |
| E2E: trục x / tốc độ | 1.3, 3.2 |
| E2E: số frame, ảnh khớp JPG, thời gian, dung lượng | 3.2 |
| E2E: chiếu quỹ đạo, `valid_t0s`, thời gian loader | 4.2 |
| Hồi quy test cũ | 5.2 |

## Dependencies

- 1.1 -> (1.2, 2.1, 2.2 song song được) -> 3.1 -> 3.2; 1.2 -> 1.3 -> 3.2; (3.2, 4.1) -> 4.2 -> 5.x.
- Ngoài: gói `scipy`, `pyarrow` từ conda-forge/pip; clip VF6_01 trong `VF/data/`.
- Không phụ thuộc mentor để làm hết feature; open item về `sensor_offset` đã hoãn.

## Timeline & Estimates

| Phase | Ước lượng |
|---|---|
| 1 Egomotion | 0.5–1 ngày (phần lâu nhất là 1.3 nếu quy ước sai) |
| 2 Chỉ mục ảnh, chất lượng | 0.5 ngày |
| 3 Converter | 0.5 ngày |
| 4 Loader | 0.5 ngày |
| 5 Hoàn thiện | 0.25 ngày |

## Risks & Mitigation

| Rủi ro | Giảm thiểu |
|---|---|
| Hiểu sai chiều extrinsic NAV hoặc quy ước heading/pitch/roll -> quỹ đạo lệch | Làm 1.3 trước mọi thứ khác; test so hướng vận tốc độc lập với extrinsic |
| Clip thô bị dời hoặc xoá, chỉ mục trỏ sai | `read_image` báo lỗi rõ kèm gợi ý chạy lại converter (0.1 s/clip) |
| VEHICLE_INFO lệch tỷ lệ (bán kính bánh) làm `speed_mismatch` báo sai | Xem phân bố lệch ở 1.3 trước khi chốt ngưỡng; ghi hệ số nếu lệch đều |

## Resources Needed

- PC (RTX 3060 không cần cho feature này; CPU đủ), conda env `tagdrive`.
- Code tham khảo: `alpamayo2/src/alpamayo2_super/load_physical_aiavdataset.py` (chỉ đọc).
