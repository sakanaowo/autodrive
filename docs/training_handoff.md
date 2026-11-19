# Bàn giao cho bên train: mẫu CoC (C) từ data VF

Tài liệu cho người dùng mẫu C mà không cần hiểu pipeline gán nhãn. Mẫu C là dạng **thô** theo paper Alpamayo-R1 (Eq. 9: quan sát, lý do, hành động): chưa có token, chưa có hội thoại. Phần bên train phải tự làm nằm ở mục 4.

- Sinh bởi: `scripts/run_coc_pipeline.py` (package `tagdrive.coc`), feature `vf-coc-pipeline`.
- Tham chiếu: `alpamayo-coc-autolabeler@4dda809` (prompt, cách chọn keyframe, 3 lượt kiểm tra), `alpamayo2@5977692` (`traj_to_action`, `build_conversation`).

## 1. Thư mục một lần chạy

```
data/coc/<run>/                          vd data/coc/terra-medium/
  run.yaml                               cấu hình mỗi lần chạy: model, effort, phiên bản prompt, commit tagdrive, chi phí
  usage.jsonl                            mỗi lượt gọi API một dòng (token, chi phí, lỗi)
  review.yaml                            kiểm tra của người (mục 3)
  coc_eval_stage{1,2,3}_*.json(l)        3 lượt VLM kiểm tra nhãn, định dạng như repo autolabeler
  superseded/                            kết quả cũ không dùng nữa (chỉ để tham khảo, pipeline không đọc)
  <clip_id>/
    keyframes.json                       mọi keyframe, kể cả keyframe bị loại và lý do
    cot_<t0_us>.yaml                     nhãn CoC, định dạng CoCAgent của repo
    samples/<t0_us>.npz                  mẫu C: mảng
    samples/<t0_us>.json                 mẫu C: text và metadata
```

Một keyframe = một nhãn = một mẫu C, `t0_us` = keyframe (µs trên trục thời gian clip, mốc 0 là frame camera sớm nhất).

## 2. Định dạng mẫu C

### `samples/<t0_us>.npz`

| Khoá | Shape, kiểu | Nội dung |
|---|---|---|
| `ego_history_xyz` | (16, 3) float64 | Vị trí xe 1.5 s trước t0 (bước 0.1 s), hệ xe tại t0 (x trước, y trái, z lên), điểm cuối (0, 0, 0) |
| `ego_history_rot` | (16, 3, 3) float64 | Hướng xe dạng ma trận xoay, cùng hệ |
| `ego_history_tvals` | (16,) float32 | −1.5, −1.4, …, 0 |
| `ego_future_xyz` | (64, 3) float64 | Vị trí xe 0.1 … 6.4 s sau t0 |
| `ego_future_rot` | (64, 3, 3) float64 | Hướng xe tương lai |
| `ego_future_tvals` | (64,) float32 | 0.1, …, 6.4 |
| `action` | (64, 2) float32 | Cột 0: gia tốc (m/s²), cột 1: độ cong (1/m, dương = rẽ trái). Tính bằng `traj_to_action` của alpamayo2, **chưa chuẩn hoá** |
| `absolute_timestamps` | (8, 4) int64 | Thời điểm thật (µs) của 4 ảnh mỗi camera |
| `relative_timestamps` | (8, 4) float32 | Giây tính từ `camera_tmin` |
| `image_frame_idx` | (8, 4) int64 | Chỉ số frame trong `camera/<CAM>.timestamps.parquet` của clip chuẩn |

Quỹ đạo và thời gian giống hệt mẫu B (`tagdrive.prep.sample`), cùng quy ước với `load_physical_aiavdataset` của alpamayo2: nội suy cubic spline cho vị trí, slerp cho hướng, ảnh lấy frame mới nhất không sau mỗi mốc t0 − 0.3, −0.2, −0.1, 0 s.

### `samples/<t0_us>.json`

| Khoá | Nội dung |
|---|---|
| `clip_id`, `t0_us`, `camera_tmin`, `ego_t0_relative`, `ego_t0_frame_idx` | Như mẫu B (`ego_t0_frame_idx` = 3: ảnh thứ 4 là ảnh tại t0) |
| `camera_names` | 8 tên `CAM_P_*`, đúng thứ tự hàng của các mảng (8, 4) |
| `image_files` | 8 × 4 đường dẫn JPG, tương đối với `source_dir` |
| `source_dir` | Thư mục clip thô trên máy sinh mẫu (`.../data/<clip_id>`); máy khác thì thay phần gốc |
| `cot` | Câu CoC của VLM (1 câu: quyết định + nguyên nhân) |
| `keyframe` | `sources`: keyframe sinh từ đâu (`meta_action` + tên hành vi, hoặc `cut_in` + track); `clamped_from_us`: mốc gốc nếu đã bị dời |
| `validation` | Điểm 3 lượt VLM tự kiểm tra (`stage1`, `stage2`, `stage3`), lượt lỗi = `null` |
| `human_review` | Kết quả người kiểm (mục 3), `null` = chưa kiểm |
| `label` | Đường dẫn YAML, model thật (`model`), effort, `coc_prompt_version`, có đưa meta-action ngang vào prompt không |
| `action_space` | Mô tả cột `action`: `normalized: false`, `dt` 0.1, nguồn code |

### Đọc ảnh

```python
import json, numpy as np, cv2
meta = json.load(open("samples/2000000.json"))
arr = np.load("samples/2000000.npz")
root = meta["source_dir"]  # đổi nếu data nằm chỗ khác
frames = np.stack([
    np.stack([cv2.cvtColor(cv2.imread(f"{root}/{f}"), cv2.COLOR_BGR2RGB) for f in row])
    for row in meta["image_files"]
]).transpose(0, 1, 4, 2, 3)  # (8, 4, 3, 1536, 1920) uint8, như image_frames của mẫu B
```

Hoặc dùng thẳng loader của tagdrive: `PreparedClip(<clip chuẩn>).sample(meta["t0_us"])` trả về cùng mảng kèm `image_frames`.

## 3. Lọc nhãn

- **`human_review`** (từ `<run>/review.yaml`, do người điền): `verdict` là `ok`, `wrong` hoặc `unsure`; `note`; `corrected_coc` nếu người viết lại câu. `cot` luôn là câu của VLM, câu người sửa nằm riêng. Gợi ý: bỏ mẫu `wrong`, hoặc thay `cot` bằng `corrected_coc` khi có.
- **`validation`**: điểm 0–1 của 3 lượt VLM kiểm tra (`*_hallucination_score` càng cao càng tệ). Repo và paper không đặt ngưỡng. **Không dùng điểm này một mình để lọc**: trên data VF, 2 nhãn sai của clip 28/02 vẫn được chấm 0.78–0.95 (mục 6).

## 4. Việc bên train phải tự làm

### 4.1 Chọn camera và `camera_indices`

Alpamayo 2 lái bằng 6 camera, số `(0, 1, 2, 3, 5, 6)` (`input_profiles.py`, `DRIVING_SIX_CAMERA_FOUR_FRAME`); số camera vào camera embedding, và model đọc tên hiển thị của từng số. Mẫu C giữ đủ 8 camera VF để đổi cách ứng mà không phải sinh lại mẫu. Đề xuất (ứng theo tên hiển thị và hướng nhìn):

| Số | Camera Alpamayo 2 (tên hiển thị) | Camera VF | Ghi chú |
|---|---|---|---|
| 0 | `camera_cross_left_120fov` ("Front left camera") | `CAM_P_FL` | ~55° |
| 1 | `camera_front_wide_120fov` ("Front camera") | `CAM_P_F` | ~55°, hẹp hơn nhiều so với 120° |
| 2 | `camera_cross_right_120fov` ("Front right camera") | `CAM_P_FR` | |
| 3 | `camera_rear_left_70fov` ("Rear left camera") | `CAM_P_LB` | |
| 5 | `camera_rear_right_70fov` ("Rear right camera") | `CAM_P_RB` | |
| 6 | `camera_front_tele_30fov` ("Front telephoto camera") | cắt giữa `CAM_P_F` | rộng ~987 px = 2 · fx · tan 15° (fx = 1842.5) cho góc ~30° |

Không dùng: `CAM_P_B` (số 4 `camera_rear_tele_30fov` chỉ có trong profile VQA), `CAM_P_L`, `CAM_P_R`. Loader của alpamayo2 sắp camera theo số tăng dần (`load_physical_aiavdataset.py`, `argsort(camera_indices)`); thêm chiều batch khi đưa vào model.

### 4.2 Hành động thành token

Hai cách, cho cùng kết quả nếu dùng đúng config của checkpoint:

1. **Dùng cột `action`** (đã là đầu ra của `traj_to_action` với mean 0, std 1): chuẩn hoá `(action − mean) / std` bằng `accel_mean/std`, `curvature_mean/std` trong `action_space_cfg` của checkpoint (không có trong repo; `Alpamayo2Super` liệt chúng ở `_keys_to_ignore_on_load_missing`), rồi chia bin như `discrete_action_space.py`: `round((a − dims_min) / (dims_max − dims_min) · (num_bins − 1))`, kẹp vào `[0, num_bins − 1]`. `dims_min`, `dims_max`, `num_bins` cũng nằm trong config checkpoint. Kết quả 64 × 2 = 128 token.
2. **Gọi thẳng tokenizer** của alpamayo2 (`DiscreteTrajectoryTokenizer.encode(hist_xyz, hist_rot, fut_xyz, fut_rot)` trong `action_space/discrete_action_space.py`) với 4 mảng quỹ đạo của mẫu C (float32, thêm chiều batch); hàm này tự gọi `traj_to_action` với bộ số chuẩn hoá của checkpoint. Nên dùng cách này để chắc khớp model.

### 4.3 Hội thoại và tokenizer

`alpamayo2_super/chat_template/conversation.py:332`, `build_conversation(data, num_tokens_per_history_traj, num_tokens_per_future_traj, components_order, components_prompt, generation_mode, include_camera_ids, camera_ids, include_frame_nums)`:

- Mẫu train: `generation_mode=False`, `components_order` có `"cot"` rồi `"traj_future"` để phần trả lời gồm `<|cot_start|>` + `cot` + `<|cot_end|>` và 128 token quỹ đạo tương lai.
- Không dùng `prepare_model_inputs` (`helper.py`): đó là hàm inference, dựng hội thoại ở chế độ sinh, không có CoC.
- Ảnh: gộp chiều camera × frame (`flatten(0, 1)`), chia 255; bộ xử lý ảnh của model tự thu nhỏ theo `min_pixels`/`max_pixels`.
- Quỹ đạo quá khứ (`ego_history_xyz/rot`) đưa riêng vào model để lấp các token giữ chỗ `<|traj_history|>`.

### 4.4 Chia train/test

Chưa làm (để cuối). Chia theo clip / chuyến / vùng, không chia theo mẫu: mẫu của cùng clip gần như trùng nhau. Paper chia theo vùng địa lý.

## 5. Sửa prompt

Prompt nằm trong `tagdrive/src/tagdrive/coc/prompts/` (copy từ repo autolabeler để sửa theo data thật):

- `coc.py`: prompt gán CoC (`system`, `images_prompt`, `meta_action_prompt`, `ego_state_prompt`, `output_prompts`).
- `stage1_evidence.py`, `stage2_behavior.py`, `stage3_causal.py`: prompt 3 lượt kiểm tra.

Sửa xong thì **đổi `PROMPT_VERSION`** trong file đó: giá trị được ghi vào từng nhãn (`coc_prompt_version`, `run.yaml`), và test so nguyên văn với repo tự bỏ qua file đã đổi phiên bản. Chạy lại pipeline vào thư mục `--out` mới (thư mục cũ sẽ bị bỏ qua vì nhãn đã có).

## 6. Khác biệt so với dữ liệu NVIDIA và các lỗi đã biết

| Điểm | NVIDIA (paper / repo) | Data VF |
|---|---|---|
| Camera trước | 120° (front wide) | `CAM_P_F` ~55°: vật trông to và gần hơn, khác biệt miền (domain gap) mà cách ứng camera nào cũng còn |
| Ảnh | Video mp4 | JPG gốc ~30 Hz, mỗi camera đôi khi mất lẻ 1 frame; `sensor_offset_ms` của calibration chưa áp vào thời gian ảnh |
| Nhãn CoC | 3 phần (quyết định, critical components, câu) | 1 câu (như code repo) |
| Model gán nhãn | GPT-5 | `gpt-6.1-terra`, effort `medium`, ảnh gốc `detail: high`; không có `temperature` nên chạy lại có thể ra câu khác |
| Meta-action trong prompt | Dọc + làn (repo **không** đưa nhóm ngang) | Dọc + **ngang**; không có nhóm làn (cần HD map) |
| Kiểm nhãn | Người kiểm chéo, 10–20% qua chuyên gia; GPT-5 chấm khớp người 92% | 3 lượt VLM tự kiểm + `review.yaml` do người điền |
| Keyframe | Lúc meta-action đổi (máy), hoặc theo Tab. 3 (người) | Meta-action + mốc bắt đầu cut-in của `CutInTagger` (dời về 2.0 s nếu sớm hơn); keyframe cách nhau < 0.5 s được gộp |

Lỗi đã biết (2026-11-19, 6 nhãn trên 2 clip):

- **VLM đọc nhầm xe chạy song song trên đường cong thành cut-in.** Clip 28/02: ego đi men vòng xuyến, một SUV chạy trên đường cong song song cách ~2.2 m bên phải. Do camera hẹp và ego đang quay trái, xe này trông như quét từ mép phải vào giữa ảnh, VLM gán "a vehicle cuts in from the right" ở cả 2 keyframe. 3 lượt tự kiểm tra không phát hiện; người kiểm đánh `wrong`. Khoảng cách ngang theo mét của tracker (`CutInTagger`) đúng hơn VLM trong trường hợp này.
- Điểm `validation` gần như luôn cao (0.70–0.99), phân biệt kém.

## 7. Số liệu lần chạy đầu (`data/coc/terra-medium`, 2026-11-19)

- 2 clip, 6 keyframe dùng được (03/03: 2.00, 5.70, 6.55, 10.50 s; 28/02: 2.20, 5.50 s). Keyframe 6.70 s đã gộp vào 6.55 s (kết quả cũ trong `superseded/`).
- Mỗi keyframe: 48 ảnh (16 cho CoC, 4 + 12 + 16 cho kiểm tra), ~153k token vào, vài trăm token ra; ~$0.157.
- Chi phí cả lần chạy (gồm keyframe đã gộp): $1.10.
