---
phase: implementation
title: Implementation Guide
description: Ghi chép triển khai scaffold tagdrive, CutInTagger trong không gian mét, adapter meta-action
---

# Implementation Guide

## Development Setup

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate tagdrive
cd tagdrive
pip install -e . --no-deps        # torch/opencv/ultralytics đã có sẵn trong env
pip install pytest "laspy[lazrs]" # nếu thiếu
python -m pytest -q
```

- Dùng `--no-deps` để pip không cài đè `opencv-python` / numpy mà env đã có (cv2 5.0.0, numpy 2.5.4, pandas 3.1.1).
- `data/` và `outputs/` trong `tagdrive/` bị gitignore (data mentor, kết quả chạy).

## Code Structure

- `src/tagdrive/`: package, cấu trúc theo design doc.
- `tests/`: pytest, không cần GPU và không cần data mentor.
- `experiments/`: spike cũ, không import vào package.

## Implementation Notes

### Core Features

- 1.1 Khung package: `pyproject.toml` (setuptools, src layout, version lấy từ `tagdrive.__version__`), extra `[track]` = ultralytics, `[lidar]` = laspy[lazrs], `[dev]` = pytest.
- 1.2 `schema`: `Tag` dataclass (stdlib), `write_jsonl` / `read_jsonl` (một tag một dòng, `ensure_ascii=False`, bỏ dòng trống).
- 1.3 `data`: `FrameSource` tách tên `<sec>-<nsec>` thành số nguyên rồi sort (không sort chuỗi), bỏ file khác mẫu; video thì `t = i / fps`. `EgoMotion` kiểm độ dài mảng trong `__post_init__`. `Clip.calib` khai báo kiểu qua `TYPE_CHECKING` (calib làm ở 2.1). Chạy thử trên CAM_P_F thật: 600 frame, 19.97 s, dt 29.5–36.9 ms (không đều, nên dùng timestamp thật).
- 2.1 `data.calib`: `image_to_ground` = `cv2.undistortPoints` (OpenCV 5 không còn `undistortPointsIter`, truyền `criteria` 50 vòng) -> tia camera -> xoay sang hệ xe -> giao `z = ground_z`; tia không đi xuống phía trước -> NaN. `load_camera_calib` chỉ nhận `CAM_P_*` (camera `CAM_F_*` là fisheye 4 hệ số, mô hình khác). Đọc thêm `sensor_offset` thành `time_offset_s`, chưa dùng. Thử calib thật CAM_P_F với `ground_z = 0`: hàng ảnh 1535 -> 5.2 m, 1300 -> 7.5 m, 1000 -> 19 m, 850 -> 106 m (gần chân trời rất nhạy, lý do giới hạn `max_fwd_m`). File extrinsics có cả `LIDAR_TOP`, `IMU`, `NAV`.
- 2.2 `data.lidar` + loader + `check_calib.py`:
  - Ước lượng `ground_z`: cách "mode của z trong vòng 3–15 m" và "trung vị z thấp nhất mỗi ô trên cả vòng" đều hỏng ở cảnh đô thị đông (xe, tường chiếm đa số ô, kết quả 0.35–0.95 m). Thu về dải đường |y| < 3 m: −0.022 ± 0.029 m trên 20 sweep, trung vị 10 sweep = 0.003 m. Gốc hệ xe gần như nằm trên mặt đường.
  - Lệch `ground_z` 0.1 m chỉ gây ~5% sai khoảng cách (camera cao ~1.78 m), nên không cần chính xác hơn.
  - E2E `check_calib.py --detect` (t = 4, 6, 8 s; sweep LiDAR lệch −32 ms so với ảnh): 7/9 khung lệch camera vs LiDAR trong ±7%; xe ở 35 m lệch +16%; một ca +92% do xe máy gần che taxi xa (điểm LiDAR trong khung thuộc xe máy), không phải lỗi calibration. Ảnh chiếu LiDAR khớp mép vật thể. SUV: x_fwd 10.5 -> 6.8 -> 7.0 m, y_lat −4.59 -> −2.34 -> −1.31 m (đi vào làn ego từ phải).
  - Quan sát: rất nhiều xe máy trong làn ego (giao thông Hà Nội); lớp hiện tại chỉ car/bus/truck, chờ mentor quyết định có tính xe máy.
- 3.1 `taggers.cut_in`: `CutInConfig` (ngưỡng vật lý + `smooth_s`), `from_yaml` báo lỗi khi có key lạ. `detect` theo từng track: làm mượt `y_lat`, `y_lat_l`, `y_lat_r` bằng trung vị trượt theo thời gian (`rolling("300ms", center=True)`, không phụ thuộc fps) -> trạng thái mỗi frame OUTSIDE (phía trước, ngoài làn) / INSIDE / NONE (ngoài 0–25 m hoặc NaN) -> chia đoạn liên tục; cut-in = có đoạn OUTSIDE >= `min_out_s` rồi đoạn INSIDE >= `min_in_s`; mỗi track tối đa 1 tag. Nếu không có frame nào cả hai góc đáy trong làn, `end_s` = frame cuối của đoạn INSIDE và `fully_inside = False`. Thời lượng đoạn = `t[last] - t[first] + dt` (dt trung vị).
- 3.2 `CutInTagger.track` / `__call__` + `viz`: model nhận qua tham số `model` (test dùng model giả cùng API `track` của ultralytics); khi không truyền thì tạo `YOLO(config.model)` mới cho mỗi clip để trạng thái ByteTrack không dính sang clip sau. Báo lỗi nếu lớp trong config không có trong `model.names`. `add_ground_columns` chiếu điểm giữa đáy và hai góc đáy (góc trái ảnh = phía +y của xe). `viz.plot_lateral` chỉ vẽ track từng đến gần làn ego (|y| < `approach_lat_m`, trong 0–25 m); `viz.write_annotated` vẽ khung + vị trí mét + vạch làn; `draw_lane` dùng chung với `check_calib.py`.
- 3.3 CLI `scripts/run_cut_in.py` + `configs/cut_in.yaml` (model trỏ `experiments/yolo11s.pt`, chạy từ gốc repo). Output `outputs/cut_in/<clip_id>/`: `tags.jsonl`, `tracks.csv`, `run.yaml` (version tagger, `ground_z`, config), tùy chọn `lateral.png`, `annotated.mp4`.
  - E2E clip thật (CAM_P_F, 600 frame, track 9 s trên RTX 3060, 49 track): 1 tag `cut_in` id 20 (car, từ phải), start 4.97, enter 7.03, end 9.87 s, conf 0.86, gần nhất 6.25 m. Không tag nhầm.
  - Mốc lệch 1.0–1.6 s so với spike pixel (tiêu chí ±0.5 s chưa đạt). SUV nhập làn chậm (y −7 -> 0 m trong ~10 s) nên mốc rất nhạy với vị trí biên làn. Vùng làn pixel của spike chiếu xuống đất: +1.17..−2.46 m ở 5.6 m, +2.51..−3.24 m ở 31 m (rộng dần, lệch phải). Không chỉnh ngưỡng theo clip.
  - Quan sát: xe làn trái chạy song song ở y ≈ +2.2..+2.5 m (không phải +3.5 m): làn hẹp hơn 3.5 m hoặc ego không ở giữa làn. Giả định "ego ở giữa làn, làn 3.5 m" là điểm yếu chính; hướng khắc phục là phát hiện vạch làn (ngoài phạm vi feature này).
  - Khung SUV bị cắt ở mép phải ảnh trước ~5.9 s (CAM_P_F ~55°), tạo bước nhảy y −2.9 -> −2.1 m; camera FR có thể bổ sung (feature sau).
- 3.4 `tagdrive.lane` + `detect(..., lane)`:
  - Chẩn đoán trước khi làm (BEV CAM_P_F tại 0.5–12 s): vạch đứt trái gần ở ~+1.1 m, vạch kế tiếp ~+4.3 m, bên phải là vỉa hè (~−2.2 m), có miệng đường nhánh bên phải lúc ~5 s (nơi SUV đi ra). Ego chạy làn ngoài cùng bên phải, lệch trái ~0.5 m so với tâm làn.
  - Đếm sơn trên BEV không che xe rất nhiễu; che pixel nằm trong khung xe của `tracks` + tìm vạch trái gần trong (0.3, 3.0) m và vạch kế tiếp cách 2.5–4.5 m: vạch gần trung vị +1.10 m (từng frame nhảy 0.4–2.7 m), vạch kế tiếp ổn định 4.1–4.4 m, bề rộng 3.08 m (IQR 3.0–3.4). Đo trực tiếp biên phải quá nhiễu (vỉa hè, xe, đường nhánh) nên biên phải = vạch trái − bề rộng.
  - Vị trí vạch = tâm có trọng số của đoạn cột liền quanh đỉnh (>= 50% đỉnh), vì vạch rộng vài pixel và `argmax` lấy cột đầu (lệch 0.08 m, test bắt được).
  - Vùng "tiến lại gần" khi có `lane`: biên ± (`approach_lat_m` − `lane_half_width_m`) = ± 1.75 m. `side` so với tâm làn thật.
  - E2E: lane (paint) trái +1.14, phải −1.94, rộng 3.07 m; 1 tag id 20, start 4.80 / enter 6.30 / end 8.77 s (spike 3.8 / 6.0 / 8.3). Biên làn dao động quanh 9–10 s và sau 18 s (vạch trái bị nhận lệch). Track + lane chạy 21 s cho 600 frame.
  - Lưu ý: enter 6.30 s trùng bước nhảy y của SUV do khung bị cắt mép phải ảnh (~5.9–6.3 s), nên mốc enter ở clip này còn phụ thuộc lỗi khung bị cắt; thêm camera FR sẽ gỡ được (feature sau).
  - Phương án bỏ: model lane detection có sẵn (UFLD/CLRNet): weights theo license CULane/CurveLanes (thường phi thương mại, phải hỏi mentor), camera khác (CULane 1640×590 ít méo, CAM_P_F 1920×1536 k1 = −0.49), CLRNet cần mmcv cũ + CUDA op, vẫn phải tự chọn biên làn ego + làm mượt, và chưa chắc nhận vỉa hè làm biên. Vỉa hè từ LiDAR: để dành, vì mentor nhấn mạnh tagging bằng video.
- 3.5 Quyết định của user (đường nhánh, start theo paper) + TTC. Xe máy: thử thêm rồi user chốt **chưa tính** (chỉ car/bus/truck); lần chạy có xe máy cho thêm 1 tag xe máy vượt trái lách vào làn (id 131).
  - Bỏ `approach_lat_m` (dải tự đặt). Start = lùi từ lúc vào làn chừng nào vận tốc ngang hướng vào tâm làn > 0.2 m/s (trung bình 0.3 s trên y đã làm mượt). Lệch có hệ thống ~ −0.12 s ở chỗ bắt đầu chuyển động (nửa cửa sổ), test cho ±0.15 s.
  - TTC: vận tốc tiếp cận từ `x_fwd` thô, trung bình 1 s (trung vị trượt làm phẳng hai đầu track, làm vận tốc ở đuôi bị nhỏ).
  - E2E: 2 tag (SUV từ đường nhánh bên phải; xe máy vượt trái rồi lách vào làn). Rủi ro mới: YOLO nhận nắp capô ego thành xe (id 205, khung rộng sát đáy ảnh, x 5.2 m, y ≈ 0) ở vài frame; chưa sinh tag vì không có đoạn ngoài làn, nhưng nên lọc khung chạm đáy ảnh.
- 3.7 (2026-11-10) Khung chạm mép dưới ảnh: `add_ground_columns` đặt `x_fwd`, `y_lat*` = NaN và `cut_bottom = True` khi `y2 >= h - 1 - 2 px`. Lý do: khung bị ảnh cắt thì cạnh dưới không phải điểm chạm đất. Bắt được nắp capô ego (id 81, 4.4–10.6 s, dải ~1370×55 px sát đáy, conf 0.3–0.4; id 340 lúc 17.5 s); trên biểu đồ lệch ngang trước đó, đường y ≈ 0 tưởng là "xe đi trước" chính là capô. Cũng loại xe id 395 (19.9 s, bị cắt đáy bên trái). Khung vẫn được dùng để che BEV khi tìm làn. E2E không đổi: 1 tag SUV.
- 4.1 `third_party/alpamayo_coc/meta_action`: copy nguyên 13 file (processor common/longitudinal/lateral, utils/constant), `cleaning.py` trích 4 hàm từ `data_structures/ego_meta_action.py` (chỉ đổi import), `NOTICE.md` + `LICENSE`. Đóng gói bằng `packages.find where = ["src", "third_party/alpamayo_coc"]` (top-level `meta_action`). Code lateral gọi `agent_xyh[...].detach().cpu().numpy()` không điều kiện -> adapter truyền ndarray con có 3 hàm đó, không cần torch.
- 4.2 `taggers.meta_action.run_meta_action`: scenario giả (1 agent "ego"), `agent_speed_along_heading = speed` (chỉ chạy tiến). Tag `ego.long.<snake>` / `ego.lat.<snake>`, thời gian = t0 + `segment_start_time` (giây), conf 1.0, `source = meta_action@alpamayo-coc-autolabeler:4dda809`, thuộc tính số của segment.
- 4.3 `data.nav` + `run_meta_action.py`: NAV 6000 dòng / 60 s (~100Hz), đoạn ảnh: 2.2–5.5 m/s, hướng 50.5–55.9°, sai số vị trí ~0.02 m. Kết quả: ego giảm tốc 0–6.5 s (đúng lúc SUV từ đường nhánh tiến lại) rồi tăng tốc lại từ 6.5 s (SUV vào làn lúc 6.30 s) = phản ứng của ego với cut-in. Hướng chỉ dao động ±2°; dao động ±2.5° lúc 12.5–13.5 s nhiều khả năng là nhiễu (Heading trùng hướng vận tốc, rung ở tốc độ thấp). Keyframe tự nhiên (bắt đầu giảm tốc, 0.0 s) bị luật keyframe của autolabeler loại vì cần >= 2 s lịch sử; NAV có 8 s trước đoạn ảnh nên có thể mở rộng.

### Patterns & Best Practices

- TDD: test fail trước, rồi code tối thiểu để pass.

## Integration Points

- third_party meta-action: chưa làm (task 4.1).

## Error Handling

- Chưa có.

## Performance Considerations

- Chưa có.

## Security Notes

- Không đọc/ghi data mentor trong test; không commit data/media/weights.
