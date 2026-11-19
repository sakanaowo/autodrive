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
3. `data.Clip` + `data.FrameSource` + `data.EgoMotion`: đầu vào chung cho mọi tagger, tách tagger khỏi nguồn data. `FrameSource` đọc được **cả mp4 lẫn thư mục ảnh có timestamp** (data mentor là JPG rời 30Hz, tên `<sec>-<nsec>.jpg`). Loader `image_folder` (thư mục ảnh của một camera + calibration của clip).
4. `taggers.CutInTagger`: YOLO + ByteTrack + luật trong **không gian mét**: chiếu đáy khung xe xuống mặt đường bằng calibration camera, luật dùng ngưỡng vật lý đặt một lần (lệch ngang, khoảng cách phía trước, thời gian), giống tinh thần ngưỡng meta-action của pipeline. Không còn vùng làn pixel chỉnh tay theo từng video (luật pixel chỉ còn trong `experiments/`).
4b. `data.CameraCalib`: đọc intrinsics + extrinsics (theo ngày) của một camera từ `Calibration_params`; `ground_z` (độ cao mặt đường trong hệ xe) ước lượng một lần từ LiDAR.
5. Copy lõi meta-action (longitudinal + lateral) vào `third_party/alpamayo_coc/` và adapter `EgoMotion -> scenario -> list[Tag]`.
6. CLI `scripts/run_cut_in.py`; test bằng `pytest`.

**Non-goals**
- Loader đầy đủ cho clip của mentor (`vf_clip`: NAV/VEHICLE_INFO -> EgoMotion, nhiều camera, calibration) và các bước VLM (bước 3–4 autolabeler với `qwen3-vl:8b`): feature riêng tiếp theo (format đã biết, xem mục Constraints).
- Chạy model Alpamayo 1/2 (không đủ VRAM). "Dùng Alpamayo" = dùng pipeline `alpamayo-coc-autolabeler` (user xác nhận 2026-11-09).
- Kênh lane của meta-action (cần HD map).
- Tag store, vector DB, UI, scale (Ray/Spark), tagger thời tiết/thời điểm.
- Thay thế ultralytics bằng YOLOX.

## User Stories & Use Cases

- Là intern, tôi chạy `python scripts/run_cut_in.py <clip_dir> --camera CAM_P_F --config configs/cut_in.yaml` và nhận `tags.jsonl` (+ video có khung, biểu đồ lệch ngang khi thêm `--viz`).
- Là intern, tôi chạy `python scripts/check_calib.py <clip_dir> --camera CAM_P_F` để xem calibration có khớp không trước khi tin khoảng cách tính ra.
- Là intern, tôi `from tagdrive.taggers import CutInTagger` để dùng trong notebook / pipeline khác.
- Là intern, khi có egomotion 10Hz, tôi gọi `run_meta_action(clip.ego)` để có tag `ego.long.*` / `ego.lat.*` làm tín hiệu rẻ (giống bước 1 của paper).
- Edge cases: clip không có xe; khung xe có đáy ở trên đường chân trời (tia không chạm đất); xe chỉ lướt qua mép vùng làn vài frame; xe chạy sẵn trong làn từ đầu; tracker đổi ID giữa chừng; clip không có `ego`.

## Success Criteria

- `pytest` pass toàn bộ (không cần GPU cho test luật và adapter).
- `run_cut_in.py` trên clip thật (`data/<clip>`, camera `CAM_P_F`) với config `cut_in.yaml` (ngưỡng vật lý) cho **đúng 1 tag** `cut_in` cho SUV đen, mốc gần thời gian thật quy đổi từ spike (start ≈ 3.8 s, enter ≈ 6.0 s, end ≈ 8.3 s; sai lệch <= 0.5 s), không tag nhầm trong 20 s. Video mẫu là CAM_P_F 2.57–11.57 s bị nén 1.5 lần nên mốc spike phải quy đổi; video mẫu không còn là E2E (không có calibration).
- Kiểm tra calibration: chiếu điểm LiDAR lên ảnh CAM_P_F khớp vật thể (xe, mép đường) khi xem bằng mắt; khoảng cách chiếu từ khung SUV lệch <= 15% so với khoảng cách từ điểm LiDAR rơi trong khung.
- Adapter meta-action: quỹ đạo giả "chạy đều rồi phanh" sinh tag giảm tốc ở đúng khoảng; "đi thẳng rồi rẽ trái" sinh tag steer left.
- Code third_party giữ nguyên header Apache-2.0, `NOTICE.md` ghi repo + commit gốc + file đã sửa.

## Constraints & Assumptions

- Conda env `tagdrive` (Python 3.12). ultralytics (AGPL-3.0) chỉ nằm trong extra `[track]`.
- Không commit video/ảnh/output dựng từ data mentor (`*.mp4`, `*.pt`, `experiments/outputs/`). Repo GitHub private.
- Làm trên nhánh `dev` (không worktree, theo yêu cầu user). Push phải hỏi user trước.
- Giả định: `EgoMotion` = mảng 10Hz `t, x, y, heading, speed` trong toạ độ mét cục bộ; loader thật sẽ chuyển đổi về dạng này.
- Format data mentor (clip 20 s, nhận 2026-11-09): 8 camera pinhole `CAM_P_{F,FL,FR,L,R,LB,B,RB}` JPG 1920×1536 30Hz; `LIDAR_TOP` `.laz` 10Hz; CSV 60 s (8 s trước, 32 s sau đoạn ảnh): NAV ~100Hz (lat/lon, Heading độ, V_2D m/s, RTK), IMU ~400Hz, VEHICLE_INFO 50Hz (speed km/h), VEHICLE_STEER 100Hz; calibration intrinsics/extrinsics JSON. Không có camera trước 120° như dataset NVIDIA (CAM_P_F ~55°).
- Data mentor không vào git, không vào vault; thư mục `VF/data` không đồng bộ Syncthing.
- Giả định: mặt đường phẳng quanh xe (để chiếu đáy khung xuống đất); làn rộng ~3.5 m nên làn ego ≈ |lệch ngang| < 1.75 m. Đây là giả định về đường, ghi rõ trong config, không chỉnh theo video.
- Quy ước calibration (đã kiểm 2026-11-09): extrinsics camera là **xe -> camera** (camera F nhìn +x, B nhìn −x, L nhìn +y); extrinsics LiDAR là **cảm biến -> xe**. Camera F méo mạnh (k1 = −0.49) nên phải khử méo trước khi chiếu.

## Questions & Open Items

- Deferred (feature sau 15h): format data mentor, mapping camera trước, đồng bộ timestamp video với GPS/IMU.
- Quyết định của user 2026-11-09 (giả định, chưa hỏi mentor): xe từ đường nhánh vào làn ego tính là cut-in; hiện chỉ tính ô tô (car/bus/truck), chưa tính xe máy; được dùng LiDAR và weights train trên CULane; làm với 1 clip hiện có.
- Mốc start theo paper Alpamayo-R1 Tab. 3: lúc xe kia bắt đầu lệch về phía làn ego (hoặc bật xi-nhan, chưa phát hiện được). Paper không định nghĩa end; end giữ = lúc vào hẳn làn ego. Mức nguy hiểm đo bằng thuộc tính (khoảng cách nhỏ nhất, TTC), không phải mốc.
- Accepted assumption: `confidence` của cut-in tạm là conf trung bình của YOLO trên đoạn, ghi rõ trong `source`.
- Accepted assumption: chưa hỗ trợ video không có calibration (như `sample_data_1.mp4`).
