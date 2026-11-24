---
phase: testing
title: Testing Strategy
description: Test pipeline gán CoC (client OpenAI giả), keyframe, mẫu C
---

# Testing Strategy

## Test Coverage Goals

- Unit test cho mọi hàm thuần trong `tagdrive.coc` và phần sửa ở `prep.sample`.
- Client OpenAI: chỉ test với client giả có `.responses.create`; **không test nào gọi mạng hay cần `OPENAI_API_KEY`**.
- Integration test: pipeline trên clip tổng hợp nhỏ (helpers sẵn có) với client giả.
- E2E trên 2 clip (03/03, 28/02): chạy tay theo các điểm dừng của planning, đối chiếu Success Criteria. Không đưa vào `pytest` vì data không có trong git và tốn tiền.
- Mục tiêu coverage: 100% code mới trong `tagdrive.coc`, trừ CLI.

## Unit Tests

### coc.config, coc.prompts

- [x] `configs/coc.yaml` đọc ra model `gpt-6.1-terra`, effort `medium`, `max_output_tokens` 25000, cửa sổ 2.0 / 6.0 / 0.5 s.
- [x] Prompt copy trùng từng chữ với repo tại `4dda809` (skip khi không có `../alpamayo-coc-autolabeler`).
- [x] Trường của `Stage1Eval`–`Stage3Eval` đúng bằng `EVAL_KEYS` của từng lượt.

### coc.openai_client

- [x] `to_responses_input`: chuỗi -> `input_text`; `Image` -> `input_image` với data URL `image/jpeg;base64`, `detail: "high"`; bytes JPG giữ nguyên (giải base64 ra đúng bytes gốc); thứ tự và vai trò giữ nguyên.
- [x] `estimate_image_tokens(1920, 1536)` ≈ 3000; ảnh nhỏ (64×64) cho số ô đúng.
- [x] `parse` gửi `model`, `input`, `text.format` (schema strict), `reasoning={"effort": ...}`, `max_output_tokens`, `store=False`; **không** có `temperature`, `seed`, `top_p`.
- [x] `status == "incomplete"` -> `IncompleteResponse` có `reason`; client giả chỉ bị gọi 1 lần.
- [x] Nội dung có mục `refusal` -> `Refusal`.
- [x] `output_parsed is None` -> lỗi parse, giữ text.
- [x] Usage: đọc token vào, cache, ra, suy luận; chi phí theo bảng giá; model không có giá -> `cost_usd is None`.
- [x] Thiếu `OPENAI_API_KEY` khi không truyền client -> lỗi rõ trước khi gọi.

### prep.sample

- [x] `image_frame_idx` (8, 4) và `image_files` trỏ đúng JPG mà `image_frames` đọc ra.
- [x] `with_images=False`: không có `image_frames`, các khoá khác giống hệt `with_images=True`.

### coc.keyframes

- [x] `ego_10hz`: lưới 0.1 s trong cửa sổ camera; heading của xe đi về bắc = π/2; tốc độ đúng.
- [x] Meta-action: đoạn dài < 1.0 s bị bỏ; đoạn bắt đầu ngoài `[lo, hi]` bị bỏ; keyframe = mốc bắt đầu đoạn.
- [x] Cut-in sớm hơn `lo` -> dời về `lo`, `clamped_from_us` = mốc gốc; muộn hơn `hi` -> bỏ.
- [x] Hai keyframe cách < 50 ms gộp, `sources` nối lại; cách 150 ms giữ cả hai.
- [x] Keyframe làm mẫu B hỏng -> `status` ghi lý do.
- [x] Mất 1 frame `CAM_P_F` trong cửa sổ (khoảng hở 66 ms) vẫn `ok`; mốc ảnh có frame gần nhất cũ hơn 0.1 s -> `status` ghi lý do.

### coc.vlm_input

- [x] `frame_times`: chọn frame mới nhất không sau mốc (frame đúng mốc thì lấy frame đó).
- [x] 16 mốc ảnh từ −2.0 đến +5.5 s; 17 mốc tốc độ từ −2.0 đến +6.0 s (như repo).
- [x] `meta_action_text` đúng định dạng repo, lateral và lane `Not Available` (lateral bật được bằng config).
- [x] `ego_speed_text`: xe đi thẳng có `v_long` = tốc độ, `v_lat` ≈ 0; trôi sang phải cho `v_lat` dương.
- [x] `coc_messages`: 8 tin nhắn đúng thứ tự (system, images_prompt, ảnh, meta_action_prompt, text, ego_state_prompt, text, output_prompts).

### coc.label, coc.validate

- [x] YAML có `event_start_frame`, `event_start_timestamp`, `coc_prompt_version`, `final_content.ego_behavior_schema.effect_on_ego_behavior`, `prompt` (tin ảnh không chứa base64), `model_usage`.
- [x] Kiểm tra: lượt 1/2/3 gửi 4/12/16 ảnh; một tin nhắn user (text trước, ảnh sau).
- [x] Điểm ngoài [0, 1] hoặc thiếu trường -> `parse_error` như repo, `ok` false.

### coc.sample

- [x] Đi thẳng đều 10 m/s: `action[:, 0]` ≈ 0, `action[:, 1]` ≈ 0.
- [x] Quay đều bán kính 50 m: độ cong ≈ 0.02 1/m.
- [x] Giảm tốc đều −1 m/s²: gia tốc ≈ −1.
- [x] `npz` + `json` nạp lại được; khoá/shape quỹ đạo giống mẫu B; `t0_us` = keyframe.

## Integration Tests

- [x] Clip tổng hợp + tag cut-in giả + client giả: chạy pipeline ra `keyframes.json`, YAML, 3 file kiểm tra (`.jsonl` + `.json`), mẫu C, `usage.jsonl`, `run.yaml`.
- [x] Chạy lại lần 2: client giả không bị gọi thêm.
- [x] Client giả ném `IncompleteResponse` ở 1 keyframe: keyframe khác vẫn chạy, mã thoát khác 0, lỗi ghi vào `usage.jsonl`.
- [x] `--dry-run`: không gọi client, không ghi file.

## End-to-End Tests (2 clip, chạy tay)

- [x] Clip 28/02 convert được với calibration chép từ 03/03 (task 3.0).

- [x] Danh sách keyframe (task 3.4), user xem.
- [x] Dry-run: chi phí ước tính dưới $2 (task 6.2): ~$1.32.
- [x] `--only 2.0`: câu CoC nhắc xe cắt vào làn ego (user đánh giá), token suy luận và chi phí thật được ghi (task 6.3).
- [x] Cả clip: đủ Success Criteria của requirements (task 6.4), trừ handoff doc. User kiểm tra: 2 nhãn của 28/02 sai (xe song song trên đường cong bị đọc thành cut-in).

## Test Data

- Clip tổng hợp từ `tests/helpers.py` (`write_nav`, `write_jpg`, `write_calib_dir`).
- Client giả: object có `.responses.create(**kwargs)` ghi lại kwargs, trả response giả với `status`, `output`, `output_text`, `incomplete_details`, `usage`, `id`, `model`.

## Test Reporting & Coverage

- `pytest -q` toàn bộ; `pytest --cov=tagdrive.coc` nếu có `pytest-cov`.
- Kết quả E2E ghi vào implementation doc và timeline vault.
