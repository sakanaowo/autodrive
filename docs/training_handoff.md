# Bàn giao cho bên train: mẫu phase 1 và phase 2 từ data VF

Tài liệu cho người dùng mẫu train mà không cần hiểu pipeline sinh ra chúng. Mẫu đã ở dạng **đưa thẳng vào model được**: collate của tagdrive dựng hội thoại, đọc ảnh, chèn token quỹ đạo và đặt nhãn loss, theo đúng cách của `alpamayo2` (`build_conversation`, `fuse_traj_tokens`, `forward`).

- Sinh bởi: `scripts/phase1.py` (bước P1.1) và `scripts/phase2.py` (bước P2.5), package `tagdrive.pipeline`.
- Mỗi lần chạy nằm trong `VF/data/pipeline/<run-id>/`. `README.md` của run và của từng bước nói bước đó nhận gì, làm gì, ra gì; `run.yaml` ghi bước nào chạy lại, bước nào dùng lại kết quả cũ (và từ đâu).
- Tham chiếu: `alpamayo-coc-autolabeler@4dda809` (prompt, keyframe, 3 lượt kiểm tra), `alpamayo2@5977692` (hội thoại, token quỹ đạo, loss), config tokenizer quỹ đạo của `nvidia/Alpamayo2-Super` (`data/hf/Alpamayo2-Super/config.json`).

## 1. Mẫu nằm ở đâu

```
data/pipeline/<run-id>/
  phase1/01_samples/       mẫu phase 1: ảnh + quỹ đạo quá khứ -> quỹ đạo tương lai
  phase2/05_samples/       mẫu phase 2: như phase 1, thêm câu CoC model phải viết trước quỹ đạo
  phase2/04_human_review/review.yaml   người duyệt câu CoC (mục 4)
  phase2/02_coc_vlm/<clip>/cot_<t0_us>.yaml   nhãn CoC đầy đủ của VLM
```

Ví dụ run cũ còn giữ dữ liệu trong `pack/`: `2026-11-26_smoke` (2 clip; phase 1: 282 mẫu, pack 16; phase 2: 6 mẫu, pack 4).

Một thư mục mẫu (giống nhau ở phase 1 và phase 2):

```
dataset.json                    thông số chung: tokenizer quỹ đạo, camera, các clip (thư mục gốc, số mẫu)
samples.jsonl                   mỗi dòng một mẫu
arrays/<clip_id>/<t0_us>.npz    quỹ đạo và thời gian ảnh của mẫu
checks.json                     kiểm tra từng mẫu (mục 3); phase 2 thêm các câu bị bỏ và lý do
```

Mọi đường dẫn trong `dataset.json` và `samples.jsonl` là **tương đối** (với thư mục mẫu hoặc thư mục clip), nên chuyển cả cây `data/` đi chỗ khác vẫn đọc được.

### Gói xuất (E1, E2): mang mẫu sang máy train

Trên web, bấm "Xuất bộ dữ liệu" ở E1 (phase 1) hoặc E2 (phase 2). Gói luôn chứa **toàn bộ** mẫu của bước nguồn, chưa chia train / val / test. E1 chỉ xuất được khi P1.2 (kiểm cấu trúc mọi mẫu) đạt.

```
<thư mục chọn>/<run>_phase<N>_<YYYYMMDD-HHMMSS>/
  dataset.json                     như trên; clips.<id>.source_dir trỏ vào clips/<clip_id>, có packed_from
  samples.jsonl                    như trên
  arrays/<clip_id>/<t0_us>.npz     như trên
  clips/<clip_id>/calibration.json hiệu chuẩn của clip
  clips/<clip_id>/<đường dẫn ảnh>  đúng các JPG mà mẫu dùng, giữ đường dẫn như trong samples.jsonl
                                   (ảnh dùng chung chỉ chép một lần)
  export.json                      phase, số mẫu, thời điểm xuất
```

- Gói đọc bằng `Phase1Collator` như một thư mục mẫu bình thường (mục 3).
- `dataset.json` → `traj_tokenizer.config` là đường dẫn tương đối tới `data/hf/Alpamayo2-Super/config.json`. Vì vậy máy train cần có `data/hf/`, đặt theo cùng bố cục tương đối so với gói.
- Mọi lần xuất được ghi vào `data/exports/index.jsonl`, kể cả gói nằm ngoài `data/exports/`.

## 2. Định dạng một mẫu

### `samples.jsonl`

| Khoá | Nội dung |
|---|---|
| `id` | `<clip_id>/<t0_us>` |
| `clip_id`, `t0_us` | Clip và thời điểm t0 (µs trên trục thời gian clip chuẩn, mốc 0 là frame camera sớm nhất) |
| `cameras` | 8 camera VF, theo thứ tự trong hội thoại: `CAM_P_FL`, `CAM_P_F`, `CAM_P_FR`, `CAM_P_LB`, `CAM_P_B`, `CAM_P_RB`, `CAM_P_L`, `CAM_P_R` |
| `images` | Mỗi camera 4 JPG (t0 − 0.3, −0.2, −0.1, 0 s), tương đối với thư mục clip thô (`dataset.json` → `clips.<id>.source_dir`) |
| `history_tokens` | 45 token quá khứ (15 bước dịch × 3), là số ô của tokenizer, **chưa cộng offset** từ vựng |
| `future_tokens` | 128 token tương lai = 64 bước × (gia tốc, độ cong) đã chuẩn hoá theo mean/std của NVIDIA rồi chia [−10, 10] thành 3000 ô; chưa cộng offset |
| `arrays` | Đường dẫn file `.npz` của mẫu |
| `cot` | (chỉ phase 2) câu CoC model phải viết: quyết định lái + nguyên nhân |

### `arrays/<clip_id>/<t0_us>.npz`

| Khoá | Shape | Nội dung |
|---|---|---|
| `ego_history_xyz`, `ego_history_rot` | (16, 3), (16, 3, 3) | Vị trí và hướng xe 1.5 s trước t0 (bước 0.1 s), hệ xe tại t0 (x trước, y trái, z lên, mét), điểm cuối (0, 0, 0) |
| `ego_future_xyz`, `ego_future_rot` | (64, 3), (64, 3, 3) | 0.1 … 6.4 s sau t0. `rot` cần cho token tương lai và loss của action expert |
| `ego_history_tvals`, `ego_future_tvals` | (16,), (64,) | −1.5 … 0 và 0.1 … 6.4 |
| `absolute_timestamps`, `relative_timestamps`, `image_frame_idx` | (8, 4) | Thời điểm thật (µs), giây tính từ ảnh sớm nhất, chỉ số frame của 32 ảnh |

Quỹ đạo theo cùng quy ước với `load_physical_aiavdataset` của alpamayo2: nội suy cubic spline cho vị trí, slerp cho hướng, ảnh lấy frame mới nhất không sau mỗi mốc.

## 3. Đọc mẫu thành batch

```python
from tagdrive.train.collate import Phase1Collator

collator = Phase1Collator.from_pretrained("data/pipeline/2026-11-26_smoke/phase2/05_samples",
                                          "data/hf/Qwen3-VL-8B-Instruct")  # hoặc id HF của VLM
batch = collator(collator.records[:1])
# input_ids, attention_mask, pixel_values, image_grid_thw (của processor), labels, ego_history_xyz/rot,
# ego_future_xyz/rot (B, ...), sample_ids
model.resize_token_embeddings(len(collator.tokenizer), mean_resizing=False)
```

- Tokenizer = tokenizer của VLM cộng token của alpamayo2 (`<i0>`…`<i3999>` và các dấu `<|traj_*|>`, `<|cot_start|>`…); token ID trùng `traj_ids` của Alpamayo2-Super. Model phải `resize_token_embeddings` trước khi train (`mean_resizing=False`: mặc định tràn 12 GB VRAM).
- `labels` = −100 ở mọi chỗ, trừ phần trợ lý viết: 128 token tương lai + 2 dấu đầu/cuối (130 token), và ở phase 2 thêm câu CoC từ `<|cot_start|>` tới `<|cot_end|>`.
- Ảnh được processor thu về `min_pixels`/`max_pixels` của Alpamayo 2: 480×384, 180 token/ảnh; 8 camera × 4 frame = 5760 token ảnh, cả chuỗi ~6.2k token.
- Chọn ít camera hơn: `Phase1Collator.from_pretrained(..., cameras=["CAM_P_FL", "CAM_P_F", "CAM_P_FR"])`. Mẫu luôn lưu đủ 8 camera để đổi lựa chọn mà không phải sinh lại.
- Xem trước hội thoại dạng chữ của một mẫu: `phase1/02_conversation/`.
- `checks.json`: quỹ đạo tương lai giải mã ngược từ 128 token lệch quỹ đạo thật tối đa ~7 cm trên mặt đường. Không mã hoá z (action space 2D).

## 4. Mẫu phase 2: câu nào được train

Mỗi keyframe (P2.1) cho một nhãn CoC của VLM (P2.2), được VLM tự kiểm 3 lượt (P2.3) và người duyệt (P2.4, `review.yaml`: `verdict` `ok` / `wrong` / `unsure`, `corrected_coc` nếu người viết lại câu). P2.5 chọn câu:

1. người đã viết `corrected_coc` → train câu đó (`cot_source: human_corrected`);
2. không thì `verdict: ok` → train câu của VLM (`cot_source: vlm`);
3. còn lại (`wrong` không có câu sửa, `unsure`, chưa duyệt) → bỏ, ghi vào `dataset.json` → `skipped` và `checks.json`.

Điểm 3 lượt tự kiểm **không dùng để lọc** (paper và repo không đặt ngưỡng; trong bộ hiện có, 2 nhãn người đánh `wrong` vẫn được chấm 0.80–0.98, điểm ảo giác chỉ 0.02–0.05). `dataset.json` → `used` ghi mỗi mẫu lấy từ nhãn nào (`coc_trace`); phần còn lại của nhãn (quyết định dọc/ngang, thành phần quan trọng, điểm) nằm trong file nhãn đó, không chép vào mẫu.

## 5. Chế độ train và chia train/val/test

Chọn `--mode smoke|full` khi gọi P1.3, P1.4 hoặc P2.6. Mặc định là `smoke` cho mọi ID run, kể cả run web có hậu tố
`_full`. Bước train lưu mode trong `training.json` và trong mục tương ứng của `run.yaml`. P1.4 dùng cùng mode và
danh sách mẫu với P1.3. P2.6 cần model phase 1 tương ứng, dùng `adapter/` ở `smoke` hoặc `checkpoint/` ở `full`.

Ở mode `smoke`, P1.3 và P2.6 mặc định chọn tối đa 16 mẫu cách đều. Bước train chỉ dùng lại `pack/` của run cũ khi
mọi ID trong pack còn có trong danh sách mẫu hiện tại. Chạy lại P1.1 hoặc P2.5 sẽ xóa `pack/` của bước đó. Có thể
truyền `--pack-ids` ở mode `smoke` để dùng đúng danh sách mẫu từ `samples.txt`.

Ở mode `full`, P1.3 và P2.6 chia theo clip bằng `configs/split.yaml`. Các clip khởi hành trong cùng ô tọa độ 2 km
vào cùng một tập. Full fine-tune model 8B cần FSDP hoặc ZeRO-3, hiện chưa được tích hợp.

Chia tập **không phải bước của data pipeline**: gói xuất (E1, E2) chưa chia, và `dataset.json` không có trường
`split` (gói cũ có trường này vẫn đọc được). Hai phase chia giống nhau, vì `dataset.json` của cả hai liệt kê mọi
clip của run, kể cả clip không có mẫu.

## 6. Sửa prompt CoC

Prompt nằm trong `tagdrive/src/tagdrive/coc/prompts/` (copy từ repo autolabeler để sửa theo data thật):

- `coc.py`, `coc_structured.py`: prompt gán CoC.
- `stage1_evidence.py`, `stage2_behavior.py`, `stage3_causal.py`: prompt 3 lượt kiểm tra.

Sửa xong thì **đổi `PROMPT_VERSION`** trong file đó: giá trị được ghi vào từng nhãn (`coc_prompt_version`) và `run.yaml` của bước. Chạy lại vào một run mới. Xem chi phí trước (không gọi API): `python scripts/phase2.py p2.2 --run <run-id> --estimate`; gọi API phải bật rõ: `python scripts/phase2.py p2.2 p2.3 --run <run-id> --api`.

## 7. Khác biệt so với dữ liệu NVIDIA và các lỗi đã biết

| Điểm | NVIDIA (paper / repo) | Data VF |
|---|---|---|
| Camera | 6–7 camera, camera trước 120°, có tele 30° | 8 camera `CAM_P_*`, 55° (trước, sau, chéo trước) và 90° (bên, chéo sau); không có tele, không có 120°. Hội thoại dùng tên camera VF, không đổi sang số camera của Alpamayo 2 |
| Ảnh | Video mp4 | JPG gốc ~30 Hz, mỗi camera đôi khi mất lẻ 1 frame; `sensor_offset_ms` của calibration chưa áp vào thời gian ảnh |
| Nhãn CoC | 3 phần (quyết định, critical components, câu) | Model chỉ học câu (`cot`); phần có cấu trúc giữ trong file nhãn |
| Model gán nhãn | GPT-5 | `gpt-6.1-terra`, effort `medium`, ảnh gốc `detail: high`; không có `temperature` nên chạy lại có thể ra câu khác |
| Meta-action trong prompt | Dọc + làn (repo **không** đưa nhóm ngang) | Dọc + **ngang**; không có nhóm làn (cần HD map) |
| Kiểm nhãn | Người kiểm chéo, 10–20% qua chuyên gia | 3 lượt VLM tự kiểm + `review.yaml` do người điền |
| Keyframe | Lúc meta-action đổi (máy), hoặc theo Tab. 3 (người) | Đầu đoạn meta-action ≥ 1 s (T2) + mốc bắt đầu cut-in của `CutInTagger` (T3); keyframe cách nhau < 0.5 s được gộp |

Lỗi đã biết, cả hai đều ở clip 28/02 (ego đi men vòng xuyến rồi lên cầu vượt), cả hai lần 3 lượt tự kiểm đều không phát hiện:

- **Lần gán nhãn có cấu trúc (26/11, `coc_structured_v1`, nhãn đang dùng): đọc sai hướng đi.** VLM viết "rẽ nhánh trái lên cầu cạn" ở cả 2 keyframe, trong khi xe đi tiếp theo vòng xuyến rồi chếch phải / chuyển sang làn phải để lên cầu vượt. Người duyệt đánh `wrong` và viết lại câu, nên 2 mẫu 28/02 train câu của người.
- **Lần gán nhãn đầu (19/11, prompt câu đơn của repo): đọc nhầm xe chạy song song trên đường cong thành cut-in.** Một SUV chạy trên đường cong song song cách ~2.2 m bên phải; do camera hẹp và ego đang quay trái, xe này trông như quét từ mép phải vào giữa ảnh. `CutInTagger` (khoảng cách ngang theo mét) không gắn cut-in ở clip này, đúng hơn VLM.
- Điểm tự kiểm gần như luôn cao (0.78–0.99), phân biệt kém.

## 8. Số liệu bộ `2026-11-26_smoke`

- 2 clip × 20 s. Phase 1: mỗi 0.1 s một mẫu hợp lệ → 282 mẫu (28/02: 89, 03/03: 193).
- Phase 2: 6 keyframe → 6 nhãn (03/03: 2.00, 5.70, 6.55, 10.50 s; 28/02: 2.20, 5.50 s) → 6 mẫu (4 câu VLM `ok` của 03/03, 2 câu người sửa của 28/02). Nhãn lấy từ lần gán nhãn có cấu trúc ngày 26/11 (`gpt-6.1-terra`, effort `medium`), chi phí $0.95 cho cả gán nhãn lẫn kiểm tra. Mỗi keyframe gửi 48 ảnh (16 cho CoC, 4 + 12 + 16 cho kiểm tra).
- Train smoke (QLoRA 4-bit, Qwen3-VL-8B) chỉ để chứng minh luồng chạy: phase 1 trên 16 mẫu, phase 2 trên 4 mẫu câu VLM `ok` của clip 03/03 (2 mẫu câu người sửa của 28/02 chưa được train). Kết quả ở `phase1/05_results/`, `phase2/07_results/`. Mode `full` (full fine-tune bf16, vision encoder LR × 0.1) có trong code, chưa chạy thật.
