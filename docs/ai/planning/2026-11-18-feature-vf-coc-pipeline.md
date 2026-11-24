---
phase: planning
title: Project Planning & Task Breakdown
description: Thứ tự task cho pipeline gán CoC trên clip VF (OpenAI Responses API) và mẫu C dạng thô
---

# Project Planning & Task Breakdown

## Trạng thái

- 2026-11-19: code xong, 220 test qua, docs xong (handoff, implementation, README, timeline). Còn: commit (user hẹn để sau). Thêm ngoài plan: `review.yaml` (người kiểm), `--offline`, `--init-review`, gộp keyframe 0.5 s, nạp `.env`.
- 2026-11-19 (sáng): requirements, design, planning, testing xong; user duyệt. Clip 28/02 đã đủ 8 camera: thêm task 3.0, chạy E2E cả 2 clip.

## Milestones

- [x] M1: Prompt, schema, config, client OpenAI có test với client giả (task 1.1–2.2)
- [x] M2: Clip 28/02 sẵn sàng; keyframe + đầu vào VLM trên 2 clip (task 3.0–3.4). **Điểm dừng**: user xem danh sách keyframe
- [x] M3: Gán nhãn, kiểm tra, mẫu C có test với client giả (task 4.1–5.1)
- [x] M4: CLI + chạy thật trên 2 clip (task 6.1–6.4). **Điểm dừng** trước mỗi lần tốn tiền: dry-run, rồi keyframe cut-in, rồi cả clip
- [x] M5: Tài liệu bàn giao, docs, kiểm tra cuối (task 7.1–7.2)

## Task Breakdown

Mỗi task làm theo TDD trên nhánh `feature-vf-coc-pipeline`. Không tự commit: hết mỗi task để working tree cho user đọc, user đồng ý mới commit. Mọi test dùng client giả, không gọi mạng.

### Phase 1: Nền

- [x] **1.1 Extra `coc` + config.** `pyproject.toml` thêm `coc = ["openai", "pydantic", "torch"]`; `configs/coc.yaml` (model, effort, `max_output_tokens`, bảng giá, cửa sổ 2 s / 6 s / 0.5 s, camera); `coc/config.py` đọc config.
  Kiểm: test đọc config, giá trị mặc định. Phụ thuộc: không.
- [x] **1.2 Prompt + schema.** `coc/prompts/coc.py`, `coc/prompts/validation.py` copy nguyên văn từ `alpamayo-coc-autolabeler@4dda809`, đầu file ghi nguồn + Apache-2.0; `coc/schemas.py` (`CoCOutput`, `Stage1Eval`–`Stage3Eval`).
  Kiểm: test so text với repo (bỏ qua nếu không có repo cạnh bên); trường schema = `EVAL_KEYS`. Phụ thuộc: không.

### Phase 2: Client OpenAI

- [x] **2.1 Hàm thuần.** `to_responses_input`, `estimate_image_tokens`, tính chi phí từ usage.
  Kiểm: unit test mục "coc.openai_client". Phụ thuộc: 1.1.
- [x] **2.2 `ResponsesClient.parse`.** Gọi `responses.create` (schema strict), xử lý `incomplete`, refusal, `output_parsed` rỗng, thiếu key, usage.
  Kiểm: unit test với client giả (kwargs gửi đi, các nhánh lỗi). Phụ thuộc: 2.1.

### Phase 3: Keyframe và đầu vào VLM

- [x] **3.0 Chuẩn bị clip 28/02.** Chép `Calibration_params/` của clip 03/03 sang clip 28/02 (chỉ thêm); `scripts/prep_clip.py`. Không chạy lại `CutInTagger`: JPG `CAM_P_F` không đổi từ lần chạy 2026-11-12 (0 tag cut-in), thư mục chỉ đổi giờ sửa do Syncthing chép thêm 7 camera.
  Kết quả (2026-11-19): 0.85 s; 357–358 frame/camera, dài 11.94 s; mỗi camera mất lẻ 2–5 frame (khoảng hở 65–69 ms, `CAM_P_F` 4 chỗ: 2.57, 3.65, 4.50, 8.60 s); `nav_poor` chỉ ngoài đoạn camera (≥ 20.18 s). Mẫu B hợp lệ: 89 (8 camera), 103 (`CAM_P_F`).
- [x] **3.1 `prep.sample`: `with_images`, `image_frame_idx`, `image_files`.**
  Kiểm: test cũ vẫn qua; test mới cho 2 khoá và `with_images=False`. Phụ thuộc: không.
- [x] **3.2 `coc/keyframes.py`.** `ego_10hz`, `meta_action_keyframes`, `cut_in_keyframes` (dời về `lo`), gộp < 50 ms, kiểm tra cửa sổ + mẫu B + quality.
  Kiểm: unit test mục "coc.keyframes". Phụ thuộc: 3.1.
- [x] **3.3 `coc/vlm_input.py`.** `frame_times` (mới nhất không sau mốc), `meta_action_text`, `ego_speed_text` (chuyển từ `experiments/coc_vf_probe.py`), `coc_messages` (8 tin nhắn, bytes JPG gốc).
  Kiểm: unit test mục "coc.vlm_input". Phụ thuộc: 1.2, 3.2.
- [x] **3.4 Keyframe trên 2 clip** (script tạm hoặc `--dry-run` sơ bộ, không gọi API).
  Kiểm: có keyframe cut-in 2.0 s (`clamped_from_us` ≈ 0.90 s); keyframe meta-action gần 5.7, 6.55, 6.7, 10.5 s (có thể lệch nhẹ vì đổi sang `GPSTime`); clip 28/02 (12 s) chỉ có keyframe trong 2.0–6.0 s; mọi keyframe `ok` hoặc có lý do. **User xem danh sách.** Phụ thuộc: 3.2, 3.3.
  Kết quả (2026-11-19, chờ user xem): 03/03 có 5 keyframe dùng được: 2.00 (cut-in, dời từ 0.90), 5.70 (`steer_right`), 6.55 (`gentle_acceleration`), 6.70 (`go_straight`), 10.50 (`maintain_speed`). 28/02 có 2: 2.20 (`steer_left`), 5.50 (`go_straight`). Với egomotion `GPSTime`, giảm tốc của 03/03 bắt đầu ở 1.20 s (trước đây 0.0 s theo `Timestamp`), vẫn trước mốc 2.0 s. Ước tính đầu vào lượt CoC: ~60k token/keyframe.

### Phase 4: Gán nhãn và kiểm tra

- [x] **4.1 `coc/label.py`.** Gọi CoC, dựng dict YAML đúng khoá của `CoCAgent` (tin ảnh thay bằng danh sách file + ts).
  Kiểm: unit test mục "coc.label". Phụ thuộc: 2.2, 3.3.
- [x] **4.2 `coc/validate.py`.** 3 lượt (4 / 12 / 16 frame), bản ghi như repo, kiểm điểm trong [0, 1].
  Kiểm: unit test mục "coc.validate". Phụ thuộc: 2.2, 3.3.

### Phase 5: Mẫu C

- [x] **5.1 `coc/sample.py`.** Mẫu B không ảnh + `traj_to_action` + CoC + điểm -> `npz` + `json`.
  Kiểm: unit test mục "coc.sample" (đi thẳng đều, quay đều, giảm tốc). Phụ thuộc: 3.1, 4.1, 4.2.

### Phase 6: Pipeline và chạy thật

- [x] **6.1 `coc/pipeline.py` + `scripts/run_coc_pipeline.py`.** `--dry-run`, `--only`, bỏ qua phần đã có, `usage.jsonl`, `run.yaml`, lỗi một keyframe không dừng cả clip.
  Kiểm: integration test với clip tổng hợp + client giả (chạy 2 lần, lần 2 không gọi client). Phụ thuộc: 3.2–5.1.
- [x] **6.2 Dry-run trên 2 clip.** In keyframe, số ảnh, token, chi phí ước tính.
  Kiểm: ước tính dưới $2. **User đồng ý mới sang 6.3.** Phụ thuộc: 6.1.
  Kết quả (2026-11-19): 7 keyframe (03/03: 5, 28/02: 2), mỗi keyframe 48 ảnh, ~155k token vào, ~6.6k ra (đoán), ~$0.19; tổng ~$1.32.
- [x] **6.3 Chạy thật `--only 2.0`, effort `medium`.** Ghi token suy luận, chi phí, thời gian.
  Kiểm: YAML + 3 file kiểm tra + mẫu C có đủ; **user đọc câu CoC** và chốt effort cho bước sau (giữ `medium` hoặc đổi). Phụ thuộc: 6.2.
  Kết quả (2026-11-19, user chạy): CoC "Decelerate to maintain a safe distance from traffic ahead as an SUV cuts in from the right at the intersection." Điểm: lượt 1 0.90 / hallucination 0.05; lượt 2 0.90, dọc 0.88, ngang 0.95, hallucination 0.08; lượt 3 decision 0.70, evidence 0.95, consistency 0.80, hallucination 0.10. Token: CoC 57.8k vào, 441 ra (395 suy luận), 16.5 s; 3 lượt kiểm tra 12.3k / 35.9k / 47.4k vào, 105–180 ra. Chi phí thật $0.158 (ước tính $0.188: đầu ra thật nhỏ hơn đoán ~10 lần, đầu vào khớp ước tính trong 4%).
- [x] **6.4 Chạy hết keyframe của 2 clip.** Kiểm: đối chiếu Success Criteria của requirements; ghi chi phí thật. Phụ thuộc: 6.3.
  Kết quả (2026-11-19, user chạy): 7/7 keyframe có YAML, đủ 3 lượt kiểm tra (mọi điểm trong [0, 1], 0 lỗi), 7 mẫu C. Tổng chi phí cả 2 lần chạy $1.096 (~$0.157/keyframe). Suy luận 74–395 token/lượt CoC. Phát hiện (sửa 2026-11-19 sau khi user xem lại): (1) **2 nhãn của clip 28/02 sai**: VLM nói có xe cắt vào từ bên phải, nhưng thực tế ego đi men theo vòng xuyến và SUV trắng chạy trên một đường cong **song song** (khoảng cách ngang trong `tracks.csv` giữ −2.0 đến −2.3 m từ 0.9 s tới ~7 s, chỉ tiến lên trước) cho tới khi lên cầu. `CutInTagger` cho 0 tag là **đúng**. Camera trước 55° cộng với ego quay trái làm xe song song trông như quét từ mép phải vào giữa ảnh. (2) 3 lượt kiểm tra **không bắt được** lỗi này (điểm 0.78–0.95): tự chấm bằng cùng họ model không thay được người kiểm. (3) Keyframe 6.55 và 6.70 của 03/03 cho cùng một câu: user đồng ý gộp keyframe cách nhau < 0.5 s (`merge_keyframes_s`), 03/03 còn 4 keyframe.

### Phase 7: Hoàn thiện

- [x] **7.1 `docs/training_handoff.md`.** Định dạng mẫu C, cách đọc ảnh, bảng ứng camera, chuẩn hoá + chia bin `action`, `build_conversation` + tokenizer, khác biệt so với data NVIDIA, nơi sửa prompt.
  Kiểm: đủ mục ở goal 7 của requirements. Phụ thuộc: 6.4.
- [x] **7.2 Docs implementation + README + timeline vault; kiểm tra cuối.** `pytest -q` (cả test cũ), `git status` không lọt data/output/key. Hỏi user trước khi commit và push. Phụ thuộc: tất cả.

## Truy vết testing -> task

| Nhóm test (testing doc) | Task |
|---|---|
| Unit coc.config, coc.prompts | 1.1, 1.2 |
| Unit coc.openai_client | 2.1, 2.2 |
| Unit prep.sample (mới) | 3.1 |
| Unit coc.keyframes | 3.2 |
| Unit coc.vlm_input | 3.3 |
| Unit coc.label, coc.validate | 4.1, 4.2 |
| Unit coc.sample | 5.1 |
| Integration pipeline (clip tổng hợp, client giả) | 6.1 |
| E2E 2 clip | 3.0, 3.4, 6.2–6.4 |
| Hồi quy test cũ | 7.2 |

## Dependencies

- 3.0 -> 3.4; 1.1 -> 1.2 -> 2.1 -> 2.2; 3.1 -> 3.2 -> 3.3 -> 3.4; (2.2, 3.3) -> 4.1, 4.2 -> 5.1 -> 6.1 -> 6.2 -> 6.3 -> 6.4 -> 7.x.
- Phase 1–2 và 3.1–3.3 làm song song được.
- Ngoài: `OPENAI_API_KEY` (user đã đặt); gói `alpamayo2_super` editable trong env; `outputs/cut_in/<clip>/tags.jsonl` (03/03 đã có, 28/02 chạy lại ở 3.0).
- Không phụ thuộc mentor.

## Timeline & Estimates

| Phase | Ước lượng |
|---|---|
| 1 Nền | 0.25 ngày |
| 2 Client | 0.5 ngày |
| 3 Keyframe, đầu vào | 0.5 ngày |
| 4 Gán nhãn, kiểm tra | 0.5 ngày |
| 5 Mẫu C | 0.25 ngày |
| 6 Pipeline, chạy thật | 0.5 ngày (chưa tính thời gian user đọc nhãn) |
| 7 Hoàn thiện | 0.25 ngày |

## Risks & Mitigation

| Rủi ro | Giảm thiểu |
|---|---|
| Tên model, giá hoặc tham số API khác tài liệu | Bước 6.3 chỉ chạy 1 keyframe; giá để trong config; chi phí thật lấy từ usage |
| Hết `max_output_tokens` vì suy luận dài (`incomplete`) | Báo lỗi rõ, không tự thử lại; chỉnh token/effort rồi chạy lại keyframe đó |
| Câu CoC sai trên camera 55° (prompt viết cho 120°) | User đọc ở 6.3 trước khi chạy cả clip; ghi lại để bên train sửa prompt |
| Keyframe meta-action lệch so với kết quả cũ vì đổi trục thời gian | So ở 3.4; lệch vài trăm ms là chấp nhận được, lệch lớn thì xem lại `ego_10hz` |
| Thư viện `alpamayo2_super` kéo phụ thuộc nặng | Import lười chỉ trong `coc/sample.py`; đã chạy thử `traj_to_action` trong env |

## Resources Needed

- PC, conda env `tagdrive` (không cần GPU cho feature này).
- Tài khoản OpenAI của user, ngân sách dưới $2 cho 2 clip.
- Code tham khảo (chỉ đọc): `alpamayo-coc-autolabeler` (prompt, `CoCAgent`, `scripts/coc_validation_stage`), `alpamayo2` (`action_space`).
