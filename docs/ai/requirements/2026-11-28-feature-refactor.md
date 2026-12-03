---
phase: requirements
title: Requirements & Problem Understanding
description: Refactor tagdrive theo các bước của pipeline (tiền xử lý, phase 1, phase 2) để mỗi bước có input, output, kiểm tra rõ ràng và ghi kết quả vào một cây thư mục duy nhất, xem được bằng VS Code
---

# Requirements & Problem Understanding

> [!warning] Đã đổi sau khi triển khai (02–03/12)
> - **T4 (chia tập) không còn là bước của data pipeline.** `t4_split` và `configs/split.yaml` vẫn còn, nhưng P1.3 và P2.6 ở mode `full` tự chia tập lúc train. P1.1 và P2.5 không đọc `split.json`, nên `dataset.json` không có `split`.
> - **`--mode smoke|full` chỉ là tham số của bước train** (P1.3, P1.4, P2.6), mặc định `smoke`. Hậu tố `_smoke` / `_full` của tên run không quyết định gì nữa.
> - **P1.1 và P2.5 không tạo `pack/` nữa.** Mode `smoke` tự chọn tối đa 16 mẫu cách đều, hoặc dùng `--pack-ids`. `pack/` của run cũ chỉ được dùng khi mọi id trong đó vẫn còn trong mẫu hiện tại. Chạy lại P1.1 hoặc P2.5 sẽ xoá `pack/`.
> - **P1.2 kiểm cấu trúc mọi mẫu** và ghi `sample_validation.json`. Xuất E1 cần P1.2 đạt. Run cũ phải chạy lại P1.2 một lần.
>
> Bảng bước và phần "Kết quả so khớp" dưới đây giữ nguyên như lúc refactor (30/11).

## Problem Statement

- Họp mentor 27/11 (`vault/00 - Inbox/Daily/2026-11-28.md`): phase 1 và 2 đã thông luồng bằng smoke run. Mentor giao (1) slide báo cáo, (2) refactor code, (3) cho xem luồng chạy thực tế: **lưu kết quả từng bước** là đủ, không cần chạy trước mặt.
- Hiện trạng:
	- 18 script nằm phẳng trong `scripts/`
	- đầu ra rải ở 6 nơi: `data/processed`, `tagdrive/outputs/*`, `data/coc/<run>`, `data/samples/phase{1,2}`, `data/packs`, `data/runs`
	- không có chỗ nào cho thấy bước nào nhận gì, trả gì
- Mẫu train có các trường không được train đọc, và `split` luôn là `None` (chưa có bước chia tập).
- Code train chỉ có smoke run (QLoRA 4-bit, ít mẫu). Paper và recipe dùng full fine-tune.

## Goals & Objectives

**Primary goals**

1. **Một danh sách bước** dùng chung cho code, cây đầu ra và slide. Mỗi bước khai báo: tên, thư mục, input (bước trước nào hoặc file nào), làm gì, output, file để xem, có tốn kém không (`cost`: train, gọi API, người làm). `run.yaml` ghi mỗi bước là `run` (chạy bằng code), `reuse` (dùng lại output cũ, kèm nguồn) hay `skipped`. Danh sách viết dưới dạng **máy đọc được** (`steps.json` trong mỗi run), để README và bảng trong slide sinh ra từ đó, và để UI làm lại sau này đọc thẳng.
2. **Bố cục data một chỗ, gửi mentor được:**
	```
	VF/data/
	  raw/<clip>/          2 clip VF gốc (28/02 đã có bản chép calibration của 03/03, giống hệt; data/linked không còn cần)
	  hf/                  tokenizer/config tải về (giữ nguyên)
	  weights/             yolo11s.pt (chuyển từ tagdrive/experiments/, 30/11)
	  pipeline/<run-id>/   README.md, run.yaml, steps.json, preprocess/, phase1/, phase2/
	```
	- Tên run: `<ngày>_<mode>`, thêm hậu tố `_b`, `_c` nếu cùng ngày chạy nhiều lần. Ngày lấy theo phần đắt nhất của run. Bộ kết quả cũ: `2026-11-26_smoke`.
	- `run.yaml` ghi: mode, clip, commit, và **nguồn gốc từng bước** (chạy lại ngày nào, hay dùng lại từ đâu).
	- Mỗi thư mục bước có `README.md` tự sinh (input, làm gì, output, file để xem, có nhúng ảnh) để đọc bằng Markdown Preview của VS Code.
3. **Tổ chức code:**
	- giữ thư viện `tagdrive.{data,prep,taggers,coc,train,...}`, chỉ sửa chỗ cần
	- thêm lớp mỏng `tagdrive.pipeline`: `steps.py` (bảng bước dạng dữ liệu, nguồn của `steps.json`), `run.py` (thư mục run, `run.yaml`, `steps.json`, README), `preprocess.py`, `phase1.py`, `phase2.py` (mỗi bước = một hàm)
	- 3 entry script `scripts/{preprocess,phase1,phase2}.py`, subcommand theo bước hoặc `all`; thêm `scripts/migrate_old.py` (chạy một lần)
	- bỏ `scripts/try_phase1_forward.py` và thư mục `experiments/` (còn trong lịch sử git)
4. **`--mode full|smoke`** cho phase 1 stage 1 và phase 2:
	- `full`: full fine-tune toàn bộ VLM, bf16, vision encoder LR × 0.1, tập train của bước chia tập. Có trong code, **chưa chạy thật** (cần ~128 GB VRAM với 8B)
	- `smoke`: QLoRA 4-bit, ít mẫu (pack), cố ý học thuộc; giống các lần chạy cũ
	- stage 2 (action expert) giống nhau ở cả hai mode: VLM đóng băng, expert train toàn bộ
5. **`--init-from`** cho phase 2: nhận model phase 1 dạng `adapter/` (smoke) hoặc `checkpoint/` (full), tự nhận biết.
6. **Dọn mẫu train** (phase 1 và 2):
	- bỏ `messages`, `image_times_us`, `split`, mảng `action` (train không đọc)
	- trường `checks` của mẫu chuyển ra file `checks.json` của bước
	- hội thoại dạng chữ sinh ra ở `phase1/02_conversation/`
	- **giữ `ego_future_rot`**: dùng khi mã hoá token tương lai và trong loss của expert (`traj_to_action` → `theta_smooth` của alpamayo2)
7. **Bước chia tập** (chỉ chạy ở mode `full`): chia theo clip, clip gom theo ô lưới toạ độ (lat/lon từ NAV, tra offline, không gửi toạ độ ra ngoài). Smoke không chia.
8. **Chuyển output cũ vào cây, rồi xoá bản cũ** (xem bảng ở mục Chuyển output cũ).

**Secondary goals**
- Meta-action chỉ tính một lần, từ egomotion của clip chuẩn. Hiện có hai cách tính: `run_meta_action.py` đọc NAV thô, còn `coc/keyframes.py` tự tính lại từ egomotion đã xử lý (`ego_10hz`). Sau refactor, bước keyframe đọc kết quả của `02_meta_action`.
- Test nhánh `full` bằng Qwen3-VL cấu hình tí hon, khởi tạo ngẫu nhiên.

**Non-goals**
- Phase 0.
- Train lại (cả stage 1, stage 2, phase 2): dùng lại kết quả smoke đã chạy trên vast.
- Gọi lại OpenAI API: dùng lại kết quả VLM và 3 lượt kiểm tra.
- Chạy thật mode `full`.
- UI: làm lại từ đầu sau đợt này, đọc `steps.json` của run. Nhánh `feature-review-ui` để nguyên.
- Thêm tagger tình huống mới (hiện chỉ có cut-in).

## Quy ước đặt tên

User chốt ngày 30/11. Trước đó cây dùng tên tiếng Việt không dấu, do Claude tự đặt chứ không phải quy ước đã thống nhất.
- Tên mà máy đọc (thư mục, file, module, hàm, khoá JSON / YAML): **tiếng Anh, `snake_case`, chỉ ASCII**. Theo quy tắc project "giữ thuật ngữ kỹ thuật bằng tiếng Anh", khớp code thư viện và paper.
- Nội dung cho người đọc (README sinh ra, tiêu đề bước trong `steps.py`, ghi chú trong `run.yaml`, note vault): tiếng Việt.
- Thứ tự bước: tiền tố số có số 0 ở đầu (`01_`, `02_`); thư mục chứa nhiều thứ dùng số nhiều (`samples/`, `checks/`, `human_labels/`).
- Ngày theo ISO, đặt ở đầu tên (`2026-11-26_smoke`, `2026-11-28-feature-refactor.md`); lần chạy sau thêm hậu tố `_b`, `_c`; không dùng `final`, `new`, `old`.
- Tên do nguồn dữ liệu đặt giữ nguyên (`CAM_P_F`, `LIDAR_TOP`, `OTHERS/NAV`).
- Mã bước giữ nguyên: T1–T4, P1.1–P1.5, P2.1–P2.7.
- "Tình huống" = *scenario* (như trong "scenario mining"): `03_scenario_tagger/`.

## Bảng bước

Quy ước:
- Thư mục tính từ `data/pipeline/<run-id>/`.
- **Chạy lại** = không tốn tiền, chạy bằng code mới rồi so với bản cũ.
- **Dùng lại** = chuyển nguyên output cũ vào.

### Tiền xử lý (`preprocess/`)

| # | Thư mục | Input | Làm gì | Output | Kiểm tra / xem | Code hiện tại | |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | `01_standard_clip/<clip>/` | `raw/<clip>` (JPG 8 camera, NAV, calibration), `configs/prep.yaml` | chỉ mục JPG theo camera, egomotion 3D từ NAV theo `GPSTime`, calibration, chất lượng | `meta.json`, `camera/*.timestamps.parquet`, `egomotion.parquet`, `calibration.json`, `quality.json` | `checks/`: `sample_<t>.png`, `frames_<t>.png`, `calib_<t>.jpg` (LiDAR chiếu lên ảnh), `checks.json` | `prep_clip.py`, `check_sample.py`, `check_calib.py` | chạy lại |
| T2 | `02_meta_action/<clip>/` | T1 egomotion | hành vi ego (dọc, ngang; không có làn), luật trên quỹ đạo | `tags.jsonl`, `ego.csv` | `ego.png` | `run_meta_action.py` | chạy lại |
| T3 | `03_scenario_tagger/<clip>/cut_in/` | `raw/<clip>` (`CAM_P_F`, LiDAR), calibration, `configs/cut_in.yaml`, `weights/yolo11s.pt` | tagger tình huống, **hiện chỉ có cut-in**: detection (YOLO) + tracking (ByteTrack) + luật làn ego theo mét | `tags.jsonl`, `tracks.csv`, `lane.csv`, `run.yaml` | `lateral.png`, `annotated.mp4` | `run_cut_in.py` | chạy lại |
| T3e | `03_scenario_tagger/eval/` | T3 `tags.jsonl`, nhãn cut-in của người | so tag với nhãn người | `results.json` (TP/FP/FN, tIoU, lệch start/end); `human_labels/<clip>.yaml` do người viết; `label_videos/<clip>.mp4` để người gán | `results.json` | `eval_tags.py`, `make_label_video.py` | chạy lại (nhãn người: dùng lại) |
| T4 | `04_split/` (chỉ `full`) | T1 `meta.json` của mọi clip | gom clip theo ô lưới toạ độ (tạm 2 km), gán cả ô vào train / val / test | `split.json` (clip → tập, ô) | không clip / ô nào ở hai tập | mới | mới |

### Phase 1: học lái (`phase1/`)

| # | Thư mục | Input | Làm gì | Output | Kiểm tra / xem | Code hiện tại | |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P1.1 | `01_samples/` | T1 mọi clip; T4 (`full`) | cắt mẫu theo t0: 8 camera × 4 ảnh (chỉ mục JPG), quỹ đạo quá khứ / tương lai, mã hoá 45 + 128 token | `samples.jsonl`, `arrays/<clip>/<t0>.npz`, `dataset.json`, `pack/` (bộ con tự chứa để train ở máy khác) | `checks.json`: lệch giải mã ngược, token bị chặn | `export_phase1.py`, `pack_phase1.py` | chạy lại |
| P1.2 | `02_conversation/` | một mẫu của P1.1, processor Qwen3-VL-8B (`data/hf`) | dựng hội thoại và collate đúng như lúc train | `<mẫu>_conversation.txt`, `<mẫu>_tokens.txt` | `<mẫu>_input.png` (ảnh như model thấy), `<mẫu>_answer.png` (chuỗi token, phần tính loss, quỹ đạo giải mã) | `show_phase1_sample.py` | chạy lại |
| P1.3 | `03_train_vlm/` | P1.1 (`pack/` khi smoke, tập train khi full), Qwen3-VL-8B | stage 1: VLM học viết 128 token quỹ đạo tương lai | `samples.txt`, `loss.csv`, `adapter/` (smoke) hoặc `checkpoint/` (full) | `loss.csv` | `train_phase1_stage1.py` | dùng lại |
| P1.4 | `04_train_expert/` | P1.3, P1.1 | stage 2: action expert học bằng flow matching, VLM đóng băng | `loss.csv`, `expert/`, `predictions.npz` | sai số (m) in ra | `train_phase1_stage2.py` | dùng lại |
| P1.5 | `05_results/` | P1.3, P1.4 | vẽ loss, quỹ đạo thật / expert / token VLM giải mã | `loss.png`, `trajectories.png` | hai ảnh | `plot_phase1_smoke.py` | chạy lại |

### Phase 2: học giải thích (`phase2/`)

| # | Thư mục | Input | Làm gì | Output | Kiểm tra / xem | Code hiện tại | |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P2.1 | `01_keyframes/<clip>/` | T1, T2, T3 `cut_in/tags.jsonl`, `configs/coc.yaml` | ứng viên từ đầu đoạn meta-action ≥ 1 s và mốc start cut-in; lọc theo cửa sổ 2 s trước / 6 s sau; gộp ứng viên cách nhau < 0.5 s | `keyframes.json` | hình timeline ứng viên / keyframe | `run_coc_pipeline.py --dry-run` | chạy lại |
| P2.2 | `02_coc_vlm/<clip>/` | P2.1, JPG `CAM_P_F` (16 ảnh, 2 Hz), meta-action dạng chữ, prompt CoC có cấu trúc | VLM (`gpt-6.1-terra`) viết CoC: quyết định lái + thành phần quan trọng | `cot_<t>.yaml`, `usage.jsonl`, `run.yaml` | câu CoC trong YAML | `run_coc_pipeline.py` | dùng lại |
| P2.3 | `03_vlm_validation/` | P2.2, cùng ảnh | VLM tự kiểm tra 3 lượt (bằng chứng, hành vi, nhân quả) | `coc_eval_stage{1,2,3}_*.json(l)` | điểm trong [0, 1] | `run_coc_pipeline.py` | dùng lại |
| P2.4 | `04_human_review/` | P2.2 | **người duyệt**: `ok` / `wrong` / `unsure`, câu sửa nếu có. Code chỉ tạo khung, không bao giờ ghi đè | `review.yaml` | `review.yaml` | `run_coc_pipeline.py --init-review` | dùng lại |
| P2.5 | `05_samples/` | P2.2, P2.4, T1 | chọn câu train (câu người sửa > câu VLM được duyệt `ok`; bỏ `wrong` không sửa, `unsure`, chưa duyệt), ghép trường phase 1 + `cot` | `samples.jsonl`, `arrays/`, `dataset.json`, `pack/` | `checks.json`: mẫu nào bị bỏ, vì sao | `export_phase2.py` | chạy lại |
| P2.6 | `06_train/` | P2.5 (`pack/` khi smoke), model phase 1 qua `--init-from` | model viết câu CoC rồi 128 token quỹ đạo; loss CE trên cả câu và quỹ đạo | `samples.txt`, `loss.csv`, `adapter/` hoặc `checkpoint/`, `generations.json`, `predictions.npz` | `generations.json` | `train_phase2.py` | dùng lại |
| P2.7 | `07_results/` | P2.6 | vẽ loss, câu và quỹ đạo trước / sau train | `loss.png`, `answers.png` | hai ảnh | `plot_phase2_smoke.py` | chạy lại |

## Kết quả so khớp

**Tiền xử lý** (30/11, `scripts/preprocess.py all --run 2026-11-26_smoke --labels-from data/labels`, chạy trên laptop):
- T1: `egomotion.parquet`, chỉ mục JPG (8 camera), `quality.json`, `calibration.json` giống hệt `data/processed`; `meta.json` chỉ khác `source_dir` (nay là đường dẫn tương đối, mang cả `data/` sang máy khác vẫn mở được)
- T2: giống hệt meta-action mà bước keyframe cũ tự tính (cùng hàm, cùng egomotion), nên P2.1 sẽ không đổi. Khác bản cũ `outputs/meta_action` (tính từ NAV thô): 28/02 có thêm `sharp_steer_left` 0–2.2 s; 03/03 có thêm `steer_left` 0–1.5 s và `maintain_speed` 0–1.2 s ở đầu clip
- T3: tag cut-in giống bản cũ (chỉ `end_s` lệch 2e-7 s); `tracks.csv` khác (45 so với 49 track id ở 03/03; YOLO chạy trên GPU khác); `lane.csv` lệch ≤ 1.3 cm (`ground_z` cũ nhập tay 0.003, nay đọc từ LiDAR)
- T3e: TP 1, FP 0, FN 0; tIoU 0.61, d_start −2.10 s, d_end +0.97 s (khớp số ngày 10/11)
- Bỏ tuỳ chọn `--detect` của `check_calib.py` (so khoảng cách camera với LiDAR theo từng xe), vẫn còn trong lịch sử git

**P1.1** (30/11, `scripts/phase1.py p1.1 --run 2026-11-26_smoke --pack-ids ../data/runs/stage1/samples.txt`):
- 282 mẫu (89 + 193), cùng tập id với `data/samples/phase1`; so theo id thì các trường giữ lại và mọi mảng (trừ `action`) giống hệt; `checks.json` giống `checks` cũ của từng mẫu; lệch giải mã tối đa 7.4 cm, 0 token bị chặn
- Thứ tự mẫu khác: run xếp clip theo tên (28/02 trước), lần xuất cũ để 03/03 trước (thứ tự gõ trên dòng lệnh). Vì vậy 16 mẫu "cách đều" chọn lại sẽ khác 16 mẫu đã train
- Quyết định: run dùng lại kết quả train thì `pack/` gồm **đúng các mẫu đã train** (`--pack-ids` = `samples.txt` của lần train đó); run mới mới chọn cách đều. Pack mới giống hệt `data/packs/phase1_16` (16 id, trường, mảng); qua collate (8 camera, processor Qwen3-VL-8B): `input_ids`, `labels`, `attention_mask`, `pixel_values`, `image_grid_thw` giống hệt; chuỗi 6192 token, 130 token tính loss mỗi mẫu
- `dataset.json` chỉ khác ở đường dẫn (nay tương đối) và bỏ `action_space`; mảng `action` bỏ khỏi mẫu và khỏi collate (expert tự tính action từ quỹ đạo)

**P1.2** (30/11, `scripts/phase1.py p1.2 --run 2026-11-26_smoke`): mẫu clip 03/03, t0 = 2.0 s qua collate thật (8 camera, processor Qwen3-VL-8B)
- `03-03_t0_2.0s_conversation.txt` (messages + chuỗi sau chat template), `_tokens.txt` (chuỗi 6192 token theo đoạn: 259 chữ, 5760 ảnh, 45 quá khứ, 128 tương lai; 130 vị trí tính loss), `_input.png`, `_answer.png`
- Ảnh vào model 480 × 384 px = 180 token ảnh (đã kiểm khớp với số token ảnh trong chuỗi); quỹ đạo giải mã từ token lệch quỹ đạo thật tối đa 2 cm
- Sửa lỗi tiêu đề của `show_phase1_sample.py` (25/11): tiêu đề hai dòng đè lên hàng ảnh đầu
- Gia tốc / độ cong thật tính bằng action space của chính tokenizer (`TrajTokenizer.future_actions`), không cần mảng `action`

**P1.3, P1.4** (30/11, `scripts/phase1.py p1.3 p1.4 --run 2026-11-26_smoke --reuse-vlm ../data/runs/stage1 --reuse-expert ../data/runs/stage2`):
- Dùng lại: chép `samples.txt`, `loss.csv`, `adapter/` (stage 1) và `expert/`, `predictions.npz` (stage 2), giống từng byte bản cũ; kiểm `samples.txt` khớp đúng 16 mẫu của `pack/` và P1.4 khớp P1.3; ngày trong `run.yaml` lấy theo `loss.csv` cũ (25/11). Bản cũ trong `data/runs/` giữ tới bước dọn
- `errors.json` (mới, tính từ `predictions.npz`): trên 16 mẫu đã train, expert lệch trung bình 1.07 m (2.76 m ở 6.4 s), VLM tự viết token lệch 1.01 m (2.61 m), đúng 54% token
- Train chuyển từ script vào thư viện: `tagdrive.train.stage1` (mode `smoke` = QLoRA như cũ; mode `full` = mọi trọng số, vision encoder LR × 0.1, lưu `checkpoint/`), `tagdrive.train.stage2` (giống nhau ở hai mode). `tagdrive.train.vlm.load_phase1` tự nhận `adapter/` hay `checkpoint/` (dùng cho `--init-from` của phase 2)
- Test mode full bằng Qwen3-VL tí hon (2 layer, CPU, transformers 4.57): cả 64 tham số có gradient khác 0, nhóm vision có LR = 0.1 × LR chính, hàng token mới khởi tạo bằng trung bình, lưu `checkpoint/` rồi nạp lại bằng `load_phase1` ra đúng trọng số (bf16); stage 2 chạy được trên VLM dạng checkpoint
- Chưa có: chạy mode full trên nhiều GPU (FSDP / DeepSpeed ZeRO-3); hiện mode full chạy trong một tiến trình, model 8B cần ~128 GB nên không chạy được trên máy hiện có

**P1.5** (30/11, `scripts/phase1.py p1.5 --run 2026-11-26_smoke`): `loss.png`, `trajectories.png` trùng hình cũ trong `data/runs/` đến từng điểm ảnh; hàm vẽ chuyển vào `tagdrive.train.viz`

**P2.1** (30/11, `scripts/phase2.py p2.1`): keyframe đọc meta-action của T2 và tag của T3 (không tự tính lại meta-action). 6 keyframe dùng được; 28/02 giống hệt `keyframes.json` cũ, 03/03 chỉ `end_s` lệch 2e-7 s (theo T3). Thêm hình `keyframes.png` (timeline ứng viên / keyframe)

**P2.2–P2.4** (30/11, `--reuse-coc ../data/coc/terra-medium-structured`, không gọi API):
- Kiểm trước khi chép: nhãn khớp đúng các keyframe của P2.1; mọi nhãn có dòng `ok` ở cả 3 lượt kiểm tra
- `cot_*.yaml`, 6 file kiểm tra, `run.yaml`, `review.yaml` giống từng byte bản cũ; `usage.jsonl` (24 dòng) tách theo bước: 6 dòng gán nhãn vào P2.2, 18 dòng kiểm tra vào P2.3
- `review.yaml`: 6/6 câu đã duyệt (ok 4, wrong 2); code không bao giờ ghi đè khi file đã có, kể cả với `--overwrite` hay `--reuse-coc`
- Gọi API chỉ khi có `--api`; `--estimate` in chi phí mà không gọi

**P2.5** (30/11, `--pack-ids ../data/runs/phase2/samples.txt`): 6 mẫu (4 câu VLM `ok` của 03/03, 2 câu người sửa của 28/02, bỏ 0). 4 mẫu chung với `data/samples/phase2` giống hệt; `pack/` giống `data/packs/phase2_4`; qua collate giống hệt (số token tính loss 155, 148, 146, 143). `checks.json` mới ghi cả câu bị bỏ và lý do

**P2.6, P2.7** (30/11, `--reuse-train ../data/runs/phase2`): chép giống từng byte; `run.yaml` ghi 4 mẫu đã train, 2 mẫu câu người sửa chưa được train. `loss.png`, `answers.png` trùng hình cũ đến từng điểm ảnh. Sửa lỗi vẽ khi chỉ có 1 mẫu (`plt.subplots(2, 1)` trả mảng 1 chiều)
- Train chuyển vào `tagdrive.train.phase2_train`; `--init-from` nhận `adapter/` (smoke) hoặc `checkpoint/` (full), mode phải khớp. Test mode full bằng Qwen3-VL tí hon: train từ `checkpoint/` phase 1, câu CoC có loss riêng, ra `checkpoint/` nạp lại được
- Bỏ mẫu C thô (`coc/sample.py`); `docs/training_handoff.md` viết lại theo mẫu P1.1 / P2.5

## Chuyển output cũ

| Output cũ | Vào |
| --- | --- |
| `data/<clip>`, `data/linked/<clip 28/02>` | `data/raw/<clip>`: **xong 30/11**; `data/linked` đã xoá; `data/<clip>` còn là symlink tạm tới `raw/<clip>` vì output cũ lưu `source_dir` tuyệt đối |
| `data/processed/<clip>` (cả `checks/`) | T1 (so với bản chạy lại) |
| `tagdrive/outputs/meta_action`, `outputs/cut_in` | T2, T3 (so với bản chạy lại) |
| `tagdrive/data/labels/*.yaml` | T3e `human_labels/` |
| `data/samples/phase1` (cả `viz/`) | P1.1, P1.2 (so với bản chạy lại) |
| `data/packs/phase1_16`, `phase2_4` | `pack/` của P1.1, P2.5 |
| `data/runs/stage1`, `stage2`, `loss.png`, `trajectories.png` | P1.3, P1.4, P1.5 |
| `data/coc/terra-medium-structured` | P2.1 (so sánh), P2.2, P2.3, P2.4 |
| `data/samples/phase2` | P2.5 (so với bản chạy lại) |
| `data/runs/phase2` | P2.6, P2.7 |

Kiểm kê 30/11 (so hash từng file cũ với cây mới): mọi file cũ hoặc có trong cây, hoặc khác theo cách dự kiến (đường dẫn tương đối, mẫu bỏ bớt trường, `tracks.csv` do YOLO chạy trên GPU khác, mẫu C thô đã bỏ, hình kiểm T1 vẽ ở mốc khác). Cây mới không có đường dẫn tuyệt đối, mọi `source_dir` trỏ vào `data/raw/`. Quyết định của user (30/11):
- **Giữ** `data/coc/terra-medium` (lần gán nhãn 19/11, có `review.yaml` duyệt lần đầu): note canvas Phase 2 còn trích để so với lần có cấu trúc; xoá sau khi note không cần nữa
- **Đã xoá** `tagdrive/experiments/outputs` (thử nghiệm 7–10/11; 4 JSON còn trong lịch sử git)
- Các mục dưới: **chưa xoá**, chờ user

**Xoá** sau khi cây mới đã kiểm tra xong, theo danh sách đường dẫn cụ thể, user xác nhận trước:
- ~~`data/coc/terra-medium`~~ (giữ, xem trên)
- `tagdrive/outputs/{label_video,check_calib,ui_mockup}` (hai cái đầu sinh lại vào cây)
- `data/slides-assets`, `superseded/`, `*.log`, `*.bak`
- 2 symlink tạm `data/<clip>` (sau khi không còn output cũ nào đọc `source_dir` cũ)
- các thư mục cũ đã chuyển hết

## User Stories & Use Cases

- Là intern, tôi chạy `python scripts/preprocess.py all --run 2026-11-26_smoke` rồi `phase1.py`, `phase2.py` cho các bước không tốn tiền. Bước dùng lại được lấy từ output cũ và ghi nguồn vào `run.yaml`.
- Là mentor, tôi mở `data/pipeline/<run>/README.md` trong VS Code, đi theo từng bước và thấy input, output, hình của bước đó.
- Là intern, tôi chuẩn bị slide: bảng bước trong slide lấy từ `steps.json`.
- Edge cases:
	- chạy lại một bước mà output đã có: hỏi hoặc cần `--overwrite`; file do người viết (`review.yaml`, `human_labels/`) không bao giờ bị ghi đè
	- bước dùng lại mà thiếu output cũ: báo lỗi rõ, không tự gọi API hay tự train
	- mode `smoke` gọi bước chia tập: bỏ qua, ghi lý do vào `run.yaml`

## Success Criteria

- [x] `data/pipeline/2026-11-26_smoke/` có đủ các thư mục trong bảng (trừ T4), mỗi thư mục có `README.md`; run có `run.yaml` và `steps.json`.
- [x] Bước chạy lại khớp bản cũ:
	- egomotion, quality, chỉ mục JPG giống hệt
	- tag cut-in và `keyframes.json` giống hệt
	- mẫu phase 1 / 2 có cùng id, token, mảng (trừ các trường đã bỏ)
- [x] Cho mẫu cũ và mẫu mới qua collate: `input_ids`, `labels`, `pixel_values` giống hệt.
- [x] Test nhánh `full` với Qwen3-VL tí hon: mọi tham số VLM có gradient, nhóm tham số vision có LR = 0.1 × LR chính, lưu và nạp lại được checkpoint.
- [x] `--init-from` nạp được cả `adapter/` cũ của stage 1 lẫn một `checkpoint/` (test với model tí hon).
- [x] Bước chia tập: test không clip / ô nào nằm ở hai tập; smoke bỏ qua.
- [x] Các test cũ còn giá trị vẫn chạy qua (34 file trong `tests/`), test của script bị bỏ thì bỏ theo.
- [x] Không gọi OpenAI API, không train lại trong suốt đợt refactor.

## Constraints & Assumptions

**Constraints**
- Không gọi API, không train lại; chỉ chạy các bước không tốn tiền.
- File do người viết không bao giờ bị code ghi đè.
- Repo tham khảo (`alpamayo2/`, `alpamayo-coc-autolabeler/`) chỉ đọc.
- conda env `tagdrive`. Model tí hon cho test chạy được trên CPU.
- Nhánh `feature-refactor` (từ `dev`).

**Quyết định của user (2026-11-28)**
- Hướng B (cây theo khối, rồi theo bước) + R2 (lớp pipeline theo khối, mỗi khối một entry script).
- Gom mọi data, kể cả nhãn người, về `VF/data/`. Không có `archive/`: output cũ chuyển vào cây hoặc xoá (xoá nếu không chỗ nào trong code dùng).
- Chỉ chạy lại phần data. Kết quả train smoke (vast) và kết quả VLM dùng lại, chuyển vào đúng bước.
- Trường nào train không dùng thì bỏ khỏi mẫu.
- Chia tập chỉ ở mode full.
- Giữ chức năng pack.
- Tên run `2026-11-26_smoke`.
- Phase 0 tạm bỏ qua. UI làm lại từ đầu sau đợt này.
- Meta-action chỉ tính một lần (T2, từ egomotion của clip chuẩn); bước keyframe đọc kết quả T2, không tự tính lại.
- Bỏ mẫu C thô (`coc/sample.py` và `<coc run>/<clip>/samples/`).
- Chia tập theo ô lưới 2 km (tạm thời).

## Questions & Open Items

- [x] **2 nhãn của clip 28/02** (2.2 s, 5.5 s): không chép `wrong` từ `terra-medium` vì câu VLM của run structured đã khác (không còn nhắc cut-in, viết "nhánh trái lên cầu"). User duyệt lại 2 câu mới (29/11): cả hai `wrong`, **sai hướng** (nhánh lên cầu nằm bên phải; meta-action ngang có Steer Right), kèm câu sửa. Đã ghi vào `data/coc/terra-medium-structured/review.yaml`.
	- Hệ quả: chạy lại P2.5 sẽ ra **6 mẫu** (4 câu VLM `ok` của 03/03 + 2 câu người sửa của 28/02), trong khi P2.6 (dùng lại) đã train trên 4. `06_train/samples.txt` giữ đúng 4 mẫu đã train; `run.yaml` ghi chênh lệch này.
- [x] Mẫu C thô của bước CoC (`<coc run>/<clip>/samples/`, `coc/sample.py`): P2.5 không đọc, đã thay thế nó. **Bỏ** cả output lẫn code, sửa `docs/training_handoff.md` theo (user, 28/11).
- [x] Cỡ ô lưới khi chia tập: **tạm 2 km** (user, 28/11; hai clip cách nhau ~6.8 km). Hạn chế đã biết: lưới có biên cứng, hai clip cùng một ngã tư nằm hai bên biên vẫn bị chia vào hai tập; cách thay thế là gom clip theo khoảng cách quỹ đạo (thành phần liên thông, ngưỡng ~1 km). Ghi trong note `Slide báo cáo - Ghi chú trình bày`.
