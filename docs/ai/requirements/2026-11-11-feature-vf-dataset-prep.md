---
phase: requirements
title: Requirements & Problem Understanding
description: Lập chỉ mục clip thô của VF (ảnh, egomotion, calibration, chất lượng) và loader cắt mẫu train theo t0 như Alpamayo
---

# Requirements & Problem Understanding

## Problem Statement

- Mentor muốn biết data thô từ xe VF cần xử lý thế nào để thành dataset train một VLA kiểu Alpamayo (báo cáo: `vault/04 - Notes/Alpamayo - Chuẩn bị dữ liệu và áp dụng cho data VF.md`, mục 5).
- Data thô hiện là một thư mục mỗi clip 20 s:
  - 8 camera `CAM_P_*`, JPG 1920×1536, khoảng 30 Hz, tên file là timestamp;
  - CSV NAV (~100 Hz), IMU, VEHICLE_INFO, VEHICLE_STEER, mỗi file dài 60 s;
  - LiDAR `.laz` và calibration theo khoảng ngày.
- Khoảng 1.4 GB cho 20 s, ảnh rời, không có quỹ đạo trong hệ xe, không có đánh dấu đoạn lỗi. Model không đọc trực tiếp được.
- Alpamayo dùng PhysicalAI-AV: mỗi clip có video 30 fps từng camera (dạng dữ liệu đến tay NVIDIA), egomotion, calibration. Mẫu train được cắt lúc đọc bằng `load_physical_aiavdataset(clip, t0)` (repo `alpamayo2`): giải mã 4 frame gần t0 − 0.3 … t0 nhất.
- Feature `tagdrive-scaffold` đã có quỹ đạo 2D 10 Hz cho tagger, nhưng đo tại vị trí bộ định vị và thiếu z, pitch, roll.

## Goals & Objectives

**Primary goals**
1. Converter `prep_clip`: clip thô VF -> thư mục clip chuẩn gồm chỉ mục ảnh từng camera (thời điểm thật của từng JPG gốc), egomotion 3D, calibration, báo cáo chất lượng. Ảnh giữ nguyên JPG gốc 30 Hz, không chép, không nén lại.
2. Loader `load_sample(clip_dir, t0_us)`: trả về mẫu train cùng khoá với `load_physical_aiavdataset` (quỹ đạo quá khứ/tương lai trong hệ xe tại t0, 4 ảnh mỗi camera).
3. Kiểm tra chất lượng tối thiểu, ghi thành khoảng thời gian lỗi; loader từ chối t0 có cửa sổ chạm khoảng lỗi.

**Non-goals** (feature sau)
- Làm mượt quỹ đạo thành gia tốc và độ cong (mục 2.3 của báo cáo): là cách mã hoá riêng của model.
- Meta-action, keyframe, gán CoC, chia tập train/đánh giá.
- Chạy hàng loạt nhiều clip, song song hoá, định dạng shard cho train.
- LiDAR (Alpamayo không dùng làm đầu vào), ẩn danh hoá mặt người/biển số.

## User Stories & Use Cases

- Là intern, tôi chạy `python scripts/prep_clip.py <raw_clip_dir> --out ../data/processed` và nhận thư mục clip chuẩn.
- Là intern, tôi gọi `valid_t0s(clip_dir)` để biết các t0 dùng được, rồi `load_sample(clip_dir, t0_us, cameras=["CAM_P_F"])` để lấy một mẫu.
- Là intern, tôi chạy `python scripts/check_sample.py <clip_dir> --t0 <s>` để xem quỹ đạo tương lai chiếu lên ảnh camera trước, kiểm tra bằng mắt.
- Edge cases:
  - camera mất 1–2 frame (VF6_01 có 599–601 ảnh mỗi camera);
  - khoảng cách giữa hai frame dao động 29.5–36.9 ms;
  - NAV dài hơn camera (60 s so với 20 s);
  - heading vượt 0/360°;
  - t0 sát đầu/cuối clip không đủ cửa sổ;
  - clip có ngày không thuộc khoảng nào của calibration.

## Success Criteria

Đo trên clip VF6_01:
- [x] Chỉ mục mỗi camera có đúng số dòng bằng số ảnh JPG; thời điểm khớp tên file JPG.
- [x] Ảnh `load_sample` trả về giống hệt file JPG gốc mới nhất có thời điểm không sau mốc yêu cầu (như `physical_ai_av`, đổi 2026-11-17).
- [x] Tốc độ tính từ egomotion lệch tốc độ VEHICLE_INFO dưới 0.3 m/s ở ít nhất 95% thời gian.
- [x] Quỹ đạo tương lai từ `load_sample`, chiếu lên `CAM_P_F` tại vài t0, nằm trên làn xe thực sự đi (kiểm tra bằng mắt).
- [x] `load_sample` chạy được ở mọi t0 trong `valid_t0s`; các t0 bị loại khớp với `quality.json`.
- [x] Khoá và shape đầu ra của `load_sample` khớp docstring của `load_physical_aiavdataset`.

## Constraints & Assumptions

**Constraints**
- Data mentor và đầu ra converter không vào git, vault hay Syncthing; đầu ra đặt ở `VF/data/processed/`.
- Chạy trên PC cá nhân (conda env `tagdrive`), không server nội bộ.
- Không tải PhysicalAI-AV; chỉ bắt chước định dạng theo code `alpamayo2`.
- Repo tham khảo chỉ đọc.

**Quyết định của user (2026-11-11)**
- Phạm vi: mẫu lái thô (bước 1, 2 tối thiểu, 3 của mục 5 báo cáo).
- Lưu theo clip, cắt mẫu lúc đọc.
- Giữ cả 8 camera, độ phân giải và tần số gốc.

**Quyết định của user (2026-11-12): không nén ảnh thành video.**
- Nguồn của VF đã là ảnh JPG; loader nào cuối cùng cũng chỉ đọc 4 ảnh mỗi camera. NVIDIA có video vì camera của họ ghi ra video, không phải vì họ ghép ảnh thành video.
- Số đo trên VF6_01 (H.264, task 3.2 cũ): CRF 17 nặng 109% JPG mà PSNR chỉ 38.8 dB; CRF 23 nặng 63%, 34.3 dB; nén lại vừa mất chất lượng vừa không tiết kiệm đáng kể, lại tốn 134 s mỗi clip.
- Giữ đủ 30 Hz (như NVIDIA giữ video 30 fps): t0 lấy từ tag (vd 4.77 s) không rơi đúng lưới 0.1 s, tracker cut-in chạy ở 30 Hz. Giảm xuống 10 Hz để tiết kiệm lưu trữ không có trong paper; chưa làm.
- Egomotion 3D ở tần số gốc, dời về gốc xe; chưa làm mượt.
- Lỗi chất lượng: ghi báo cáo, loader bỏ t0 lỗi, không bỏ clip.

**Giả định (chờ mentor xác nhận)**
- A1. Cửa sổ mặc định theo code Alpamayo 2: 16 điểm quá khứ (t0−1.5 s đến t0), 64 điểm tương lai, bước 0.1 s, 4 ảnh mỗi camera. Chỉnh được bằng tham số.
- A2. Bộ định vị đã tự bù góc lắp `Ins2body_angle_*` (0.5°, 0°, 0.17°) và cánh tay đòn ăng-ten `Ins2gnss_vector_*`. Pose đọc từ NAV là pose của bộ NAV.
- A3. Không áp `sensor_offset` (0, −33.33, −66.67 ms tuỳ camera) vào timestamp; lưu nguyên vào metadata.
- A4. Gốc xe là gốc của hệ toạ độ calibration (x trước, y trái, z lên); dùng extrinsic `NAV` trong file calibration để dời pose về gốc này.

## Questions & Open Items

- [x] Ý nghĩa và dấu của `sensor_offset`: **hoãn, chưa hỏi mentor** (user, 2026-11-11). Lý do: xe ≥ 50 km/h chỉ gặp trên đường lớn. Ở 30 km/h, 67 ms vẫn là ~0.56 m, nên giữ giả định A3 (lưu nguyên, áp sau được chỉ bằng cách đổi thời điểm trong chỉ mục). Nếu E2E chiếu quỹ đạo lên camera bên lệch rõ thì quay lại câu này.
- [x] Chiều của extrinsic NAV/IMU/LiDAR: **đã xác minh** (task 1.3): NAV là sensor -> vehicle, trục x xe lệch hướng vận tốc trung vị 0.00°. Ghi chú gốc: camera là vehicle -> camera, nhưng giá trị NAV/IMU/LiDAR (LiDAR cao +1.88 m) trông như sensor -> vehicle. Xác minh bằng test E2E "trục x xe trùng hướng vận tốc"; hỏi mentor nếu test không phân định được.
- [x] Gốc hệ xe: **hiệu chỉnh dần, dựa vào test** (user, 2026-11-11). Bằng chứng đã có: `ground_z` ước lượng từ LiDAR ≈ 0.00 ± 0.03 m (feature `tagdrive-scaffold`), nên gốc nằm trên mặt đường; extrinsic NAV có x = y = 0, nên gốc nằm ngay dưới bộ NAV theo phương ngang. Vị trí dọc xe (cầu sau hay giữa xe) chưa biết, không ảnh hưởng quỹ đạo tương đối.
- [x] Đơn vị cột `*_std`: suy từ giá trị trên VF6_01 (RTK, `Status` = 42 suốt clip).
  - `Latitude_std`, `Longitude_std`, `Altitude_std` (0.02–0.07) là **mét**: nếu là độ thì sai số tới vài km, vô lý với RTK.
  - `Ve_std`, `Vn_std`, `Vu_std` (0.01) là **m/s**.
  - `Roll_std`, `Pitch_std`, `Heading_std` (0.03–0.28) là **độ**: nếu là radian thì heading sai tới 16°, vô lý với INS + RTK.
  - Ngưỡng ban đầu: `pos_std_max` 0.1 m (RTK mất fix thường nhảy lên 0.3 m trở lên), `heading_std_max` 0.5°. VF6_01 không có đoạn nào vượt.

