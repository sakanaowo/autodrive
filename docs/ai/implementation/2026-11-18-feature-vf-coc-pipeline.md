---
phase: implementation
title: Implementation Guide
description: Ghi chép triển khai pipeline gán CoC cho clip VF (OpenAI Responses API) và mẫu C dạng thô
---

# Implementation Guide

## Development Setup

- Conda env `tagdrive`: `pip install -e ".[dev,lidar,prep,coc]"`. Extra `coc` = `openai` 3.51, `pydantic` 2.14, `torch` 2.8, `python-dotenv` 1.2.4 (bản cài 2026-11-19).
- `traj_to_action` cần gói `alpamayo2_super`: `pip install -e ../alpamayo2` (env `tagdrive` đã cài editable).
- API key: `OPENAI_API_KEY` export trong shell, hoặc trong `tagdrive/.env` (git-ignored). Chỉ CLI nạp `.env`.

## Code Structure

```
src/tagdrive/coc/
  config.py          CocConfig + Price (configs/coc.yaml)
  prompts/           copy prompt của alpamayo-coc-autolabeler@4dda809: coc.py, stage{1,2,3}_*.py (bên train sửa ở đây)
  schemas.py         Pydantic: CoCOutput, Stage1Eval..Stage3Eval, check_scores
  openai_client.py   Image, to_responses_input, ước tính token ảnh, usage, ResponsesClient (responses.create), load_env_file
  keyframes.py       ego_10hz, meta_action_keyframes, cut_in_keyframes, merge_keyframes, check_keyframe, select_keyframes
  vlm_input.py       latest_frame_idx, select_frames, meta_action_text, ego_speed_text, coc_messages (8 tin nhắn)
  label.py           label_keyframe -> dict YAML (khoá của CoCAgent), write_label
  validate.py        3 lượt kiểm tra, bản ghi như scripts/coc_validation_stage, finalize_json
  sample.py          traj_actions (traj_to_action), build_c_sample, write_c_sample
  review.py          review.yaml: load_review, review_for, review_template
  pipeline.py        run_clip: chọn keyframe -> nhãn -> kiểm tra -> mẫu C; bỏ qua phần đã có; offline
src/tagdrive/prep/sample.py   + ego_v; sample(..., with_images) trả thêm image_frame_idx, image_files
configs/coc.yaml
scripts/run_coc_pipeline.py   CLI: --dry-run, --only, --offline, --init-review
tests/test_coc_*.py, tests/helpers.py (+ FakeOpenAI)
docs/training_handoff.md      tài liệu cho bên train
```

## Implementation Notes

### Client OpenAI (task 2.1–2.2)

- Gọi `responses.create` với `text.format = type_to_text_format_param(schema)` (đúng schema strict mà `responses.parse` gửi), rồi tự kiểm `status` và parse. Lý do: `responses.parse` parse JSON ngay trong SDK, nên khi `incomplete` nó ném lỗi validation và mất cả `status` lẫn usage đã tính tiền. `type_to_text_format_param` nằm trong `openai.lib._parsing` (API nội bộ): nâng SDK thì chạy lại test.
- Không gửi `temperature`, `seed`, `top_p`; `store=False`; `reasoning.effort`, `max_output_tokens` (gồm token suy luận). SDK tự thử lại 408/409/429/5xx và lỗi kết nối (`max_retries` 5). `incomplete` không tự thử lại.
- Ảnh: bytes JPG gốc (không encode lại), data URL, `detail: high`. Ước tính token ảnh theo ô 32 px, tối đa 2500 ô, × 1.2: 1920×1536 -> 2904. Đo thật: lượt CoC 57.8k token vào, ước tính 59.9k.

### Đối chiếu repo khi dựng đầu vào VLM (task 3.3)

- Repo **không** đưa meta-action ngang vào prompt (gán `Lateral` bị comment trong `MetaActionLoader`). User chọn đưa vào (`feed_lateral_meta_action: true`); mặc định trong code vẫn như repo.
- Chuỗi tốc độ 17 mốc (−2.0 … 0.0, +0.5 … +6.0 s) như `VectorLoader.convert_speed_to_text`; probe cũ dùng 16. Dấu tốc độ ngang theo câu prompt (dương = phải); phép đổi trục trong `trajdata.py` của repo có vẻ cho dương = trái.
- Kiểm tra frame: mỗi mốc 2 Hz phải có frame `CAM_P_F` cũ hơn ≤ 0.1 s. Không dùng "cửa sổ không chạm `camera_gap`": clip 28/02 mất lẻ 1 frame ở 4 chỗ, luật đó loại mọi keyframe.

### Keyframe (task 3.2, 3.4)

- Meta-action chạy trên egomotion của `tagdrive.prep` (`GPSTime`), 10 Hz, trên đoạn có camera. Giảm tốc của 03/03 bắt đầu 1.20 s (trước đây 0.0 s theo `Timestamp`).
- Cut-in: thời gian `CutInTagger` tính từ frame `CAM_P_F` đầu, đổi sang trục clip. Start 0.90 s < 2.0 s -> dời về 2.0 s, ghi `clamped_from_us`.
- Gộp keyframe bắt đầu < 0.5 s sau keyframe đầu nhóm (`merge_keyframes_s`, user 2026-11-19): 03/03 có 6.55 và 6.70 s cùng một câu CoC.

### Clip 28/02 (task 3.0)

- Chép `Calibration_params/` của 03/03 (mentor xác nhận dùng chung), convert 0.85 s. 357–358 frame/camera, 11.94 s; mỗi camera mất lẻ 2–5 frame; mẫu B hợp lệ 89 (8 camera). JPG `CAM_P_F` không đổi từ lần chạy `CutInTagger` 2026-11-12 (0 tag), không chạy lại YOLO.

### Kết quả chạy thật (task 6.3–6.4, `data/coc/terra-medium`)

| Clip | t0 (s) | Nguồn | Câu CoC | Người kiểm |
|---|---|---|---|---|
| 03/03 | 2.00 | cut-in (dời từ 0.90) | Decelerate to maintain a safe distance from traffic ahead as an SUV cuts in from the right at the intersection. | chưa |
| 03/03 | 5.70 | steer_right | Slow down to maintain a safe distance from the SUV cutting into the lane from the right. | chưa |
| 03/03 | 6.55 | gentle_acceleration + go_straight | Maintain a safe distance from the SUV cutting into the lane from the right. | chưa |
| 03/03 | 10.50 | maintain_speed | Maintain a safe distance from the lead SUV while traveling at a steady speed. | chưa |
| 28/02 | 2.20 | steer_left | Adjust speed along the curved road toward the ramp as a vehicle cuts in ahead from the right. | **wrong** |
| 28/02 | 5.50 | go_straight | Maintain a safe distance from the vehicle that cuts in from the right while following the curving ramp through the intersection. | **wrong** |

- Chi phí: $1.10 cho 7 keyframe (kể cả 6.70 s đã gộp, nằm trong `superseded/`), ~$0.157/keyframe. Lượt CoC: ~58k token vào, vài trăm token ra (suy luận 74–395), ~16 s cho keyframe đầu. Gần như toàn bộ tiền là token ảnh.
- 3 lượt kiểm tra: mọi điểm trong [0, 1], 0 lỗi; điểm 0.70–0.99, thấp nhất ở 2 keyframe đầu cut-in.
- **Lỗi VLM**: clip 28/02, ego đi men vòng xuyến, SUV trắng chạy đường cong song song (khoảng cách ngang trong `tracks.csv` giữ −2.0 … −2.3 m từ 0.9 s tới ~7 s). Camera 55° + ego quay trái làm xe trông như quét vào giữa ảnh -> VLM gán cut-in. 3 lượt tự kiểm tra không bắt được; `CutInTagger` cho 0 tag là đúng. Ghi vào `review.yaml` (`verdict: wrong`).
- `action` trên 03/03 tại 2.0 s: gia tốc −0.6 … −0.9 m/s² rồi dương ở cuối cửa sổ, khớp ego phanh rồi tăng tốc; 3 phép thử tổng hợp (thẳng đều, quay R = 50 m, giảm tốc −1 m/s²) đúng tới sai số 0.05.

## Error Handling

- Lỗi API ở lượt CoC: không ghi YAML, ghi `usage.jsonl` (kèm token đã tính tiền), chạy tiếp keyframe khác, mã thoát 1.
- Lỗi một lượt kiểm tra: ghi bản ghi `ok: false` (`error` hoặc `parse_error` như repo), chạy lại lần sau sẽ gọi lại đúng lượt đó.
- `--offline`: không tạo client; phần cần API được ghi `offline: needs an API call, skipped`.

## Security Notes

- Key chỉ từ biến môi trường hoặc `tagdrive/.env` (git-ignored, Syncthing đồng bộ giữa 2 máy của user). Không in, không ghi key.
- Chỉ gửi ảnh `CAM_P_F` và text prompt (mentor cho phép 2026-11-18); `store=False`. Đầu ra dưới `VF/data/coc/`, ngoài git.
