---
phase: requirements
title: Requirements & Problem Understanding
description: Scaffold package tagdrive, đóng gói CutInTagger, adapter meta-action từ alpamayo-coc-autolabeler
---

# Requirements & Problem Understanding

## Problem Statement

- `tagdrive` hiện chỉ có script thử nghiệm rời trong `experiments/` (probe Qwen, probe prompt CoC, spike `track_cutin.py`). Không có package, không có định dạng tag chung, không test.
- Mentor (2026-11-09) yêu cầu: đóng phần Detection + Tracking thành **một class** dùng để phát hiện cut-in.
- Chiều 2026-11-09 mentor gửi data sample (6 camera, LiDAR top, GPS trajectory, IMU). Khi đó cần cắm được pipeline meta-action / keyframe của `alpamayo-coc-autolabeler` mà không phải viết lại từ đầu.
- Người dùng: chính mình (intern) và mentor đọc kết quả tag.

## Goals & Objectives

**Primary goals**
1. Package Python `tagdrive` (src layout, cài bằng `pip install -e .` trong conda env `tagdrive`).
2. `schema.Tag` + đọc/ghi JSONL: định dạng chung cho mọi tagger.
3. `data.Clip` + `data.FrameSource` + `data.EgoMotion`: đầu vào chung cho mọi tagger, tách tagger khỏi nguồn data. `FrameSource` đọc được **cả mp4 lẫn thư mục ảnh có timestamp** (data mentor là JPG rời 30Hz, tên `<sec>-<nsec>.jpg`). Loader `video_only` (mp4) và `image_folder` (thư mục ảnh của một camera).
4. `taggers.CutInTagger`: YOLO + ByteTrack + luật vùng làn ego, tham số đọc từ `configs/`.
5. Copy lõi meta-action (longitudinal + lateral) vào `third_party/alpamayo_coc/` và adapter `EgoMotion -> scenario -> list[Tag]`.
6. CLI `scripts/run_cut_in.py`; test bằng `pytest`.

**Non-goals**
- Loader đầy đủ cho clip của mentor (`vf_clip`: NAV/VEHICLE_INFO -> EgoMotion, nhiều camera, calibration) và các bước VLM (bước 3–4 autolabeler với `qwen3-vl:8b`): feature riêng tiếp theo (format đã biết, xem mục Constraints).
- Chạy model Alpamayo 1/2 (không đủ VRAM). "Dùng Alpamayo" = dùng pipeline `alpamayo-coc-autolabeler` (user xác nhận 2026-11-09).
- Kênh lane của meta-action (cần HD map).
- Tag store, vector DB, UI, scale (Ray/Spark), tagger thời tiết/thời điểm.
- Thay thế ultralytics bằng YOLOX.

## User Stories & Use Cases

- Là intern, tôi chạy `python scripts/run_cut_in.py <video> --config configs/cut_in/sample_data_1.yaml` và nhận `tags.jsonl` (+ video có khung khi thêm `--viz`).
- Là intern, tôi `from tagdrive.taggers import CutInTagger` để dùng trong notebook / pipeline khác.
- Là intern, khi có egomotion 10Hz, tôi gọi `run_meta_action(clip.ego)` để có tag `ego.long.*` / `ego.lat.*` làm tín hiệu rẻ (giống bước 1 của paper).
- Edge cases: video không có xe; xe chỉ lướt qua mép vùng làn vài frame; xe chạy sẵn trong làn từ đầu; tracker đổi ID giữa chừng; clip không có `ego`.

## Success Criteria

- `pytest` pass toàn bộ (không cần GPU cho test luật và adapter).
- `run_cut_in.py` trên `temp/sample_data_1.mp4` với config mẫu cho **đúng 1 tag** `cut_in`, `start_s/enter/end_s` khớp spike 2026-11-08 (0.8 / 2.28 / 3.84 s, sai lệch <= 1 frame).
- `run_cut_in.py` trên thư mục ảnh thật `data/<clip>/CAMERA/CAM_P_F` với config `vf6_cam_p_f.yaml` cho **đúng 1 tag** `cut_in`, mốc gần thời gian thật đã quy đổi (start ≈ 3.8 s, enter ≈ 6.0 s, end ≈ 8.3 s; sai lệch <= 0.5 s). Video mẫu là CAM_P_F 2.57–11.57 s bị nén 1.5 lần nên mốc spike phải quy đổi.
- Adapter meta-action: quỹ đạo giả "chạy đều rồi phanh" sinh tag giảm tốc ở đúng khoảng; "đi thẳng rồi rẽ trái" sinh tag steer left.
- Code third_party giữ nguyên header Apache-2.0, `NOTICE.md` ghi repo + commit gốc + file đã sửa.

## Constraints & Assumptions

- Conda env `tagdrive` (Python 3.12). ultralytics (AGPL-3.0) chỉ nằm trong extra `[track]`.
- Không commit video/ảnh/output dựng từ data mentor (`*.mp4`, `*.pt`, `experiments/outputs/`). Repo GitHub private.
- Làm trên nhánh `dev` (không worktree, theo yêu cầu user). Push phải hỏi user trước.
- Giả định: `EgoMotion` = mảng 10Hz `t, x, y, heading, speed` trong toạ độ mét cục bộ; loader thật sẽ chuyển đổi về dạng này.
- Format data mentor (clip 20 s, nhận 2026-11-09): 8 camera pinhole `CAM_P_{F,FL,FR,L,R,LB,B,RB}` JPG 1920×1536 30Hz; `LIDAR_TOP` `.laz` 10Hz; CSV 60 s (8 s trước, 32 s sau đoạn ảnh): NAV ~100Hz (lat/lon, Heading độ, V_2D m/s, RTK), IMU ~400Hz, VEHICLE_INFO 50Hz (speed km/h), VEHICLE_STEER 100Hz; calibration intrinsics/extrinsics JSON. Không có camera trước 120° như dataset NVIDIA (CAM_P_F ~55°).
- Data mentor không vào git, không vào vault; thư mục `VF/data` không đồng bộ Syncthing.
- Giả định: vùng làn ego là hình thang cố định trong ảnh (camera gắn cố định), chỉnh theo từng nguồn video qua config.

## Questions & Open Items

- Deferred (feature sau 15h): format data mentor, mapping camera trước, đồng bộ timestamp video với GPS/IMU.
- Deferred (chờ mentor): định nghĩa cut-in (đường nhánh? cần ego phản ứng?), có tính xe máy không.
- Accepted assumption: `confidence` của cut-in tạm là conf trung bình của YOLO trên đoạn, ghi rõ trong `source`.
