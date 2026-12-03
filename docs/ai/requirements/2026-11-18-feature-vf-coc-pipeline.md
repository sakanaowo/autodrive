---
phase: requirements
title: Requirements & Problem Understanding
description: Gán nhãn CoC cho clip VF theo pipeline alpamayo-coc-autolabeler (keyframe, VLM qua OpenAI, kiểm tra nhãn) và ghép thành mẫu C dạng thô cho bên train
---

# Requirements & Problem Understanding

## Problem Statement

- Feature `vf-dataset-prep` đã biến clip VF thành clip chuẩn (A) và cắt được mẫu lái (B) tại t0 bất kỳ. Chưa có mẫu có giải thích (C): mẫu lái tại t0 = keyframe, kèm câu CoC (Chain of Causation) nói ego quyết định gì và vì sao.
- Quy trình gán CoC của NVIDIA (repo `alpamayo-coc-autolabeler`, chỉ đọc) gồm 5 bước: meta-action, chọn keyframe, cắt cửa sổ 8 s, gọi VLM với prompt CoC, VLM kiểm tra nhãn. Repo đọc video mp4 camera trước 120°, gọi model qua wrapper chỉ nhận diện tên `gpt-5*`, và không có bước ghép nhãn với mẫu lái.
- Đã thử: Qwen 7B/8B local không nhận ra cut-in (2026-11-07, 2026-11-10). `experiments/coc_vf_probe.py` là bản thử bước 4 trên JPG `CAM_P_F` qua ollama (ảnh thu còn 640 px, chọn ảnh gần nhất, đọc NAV thô theo `Timestamp`).
- Kiến thức nền: vault `04 - Notes/Dataset/` (`Quy trình A -> C`, `Quy trình B -> C`, `C. Mẫu CoC + mẫu lái có giải thích`, `prompt`).

## Goals & Objectives

**Primary goals** (trên 2 clip `20260303_0900_VF6_01` và `20260228_1251_VF6_01`, cả hai đủ 8 camera)

0. **Chuẩn bị clip 28/02** (đủ 8 camera từ 2026-11-19): chép calibration của clip 03/03 sang (mentor xác nhận dùng chung), chạy `prep_clip.py`, chạy lại `run_cut_in.py` trên `CAM_P_F` mới.
1. **Keyframe** từ hai nguồn:
   - meta-action dọc và ngang của autolabeler, chạy trên egomotion của `tagdrive.prep` (theo `GPSTime`), 10 Hz, **không có nhóm làn**; lọc như `keyframe_auto_select.py`: hành vi dài ít nhất 1 s, còn đủ 2 s trước và 6 s sau trong clip;
   - mốc bắt đầu cut-in của `CutInTagger` (theo paper Tab. 3). Nếu mốc này sớm hơn keyframe hợp lệ sớm nhất (cần đủ 2 s ảnh trước), dời về mốc hợp lệ sớm nhất và ghi lại mốc gốc. Clip 03/03: `CutInTagger` cho start 0.90 s (`start_observed = false`, xe đã lệch từ trước khi được track) nên keyframe = 2.0 s.
   Mỗi keyframe ghi nguồn của nó. Keyframe meta-action gần nhau vẫn giữ hết như repo (mỗi cái là một lần đổi hành vi), chỉ gộp khi trùng mốc.
2. **Đầu vào VLM từ JPG** `CAM_P_F`: 16 ảnh 2 Hz từ keyframe − 2.0 s đến + 5.5 s, mỗi mốc lấy ảnh mới nhất không sau mốc đó (như loader B), **độ phân giải gốc** 1920×1536; text meta-action và tốc độ ego mỗi 0.5 s; prompt nguyên văn `coc.py`, đúng thứ tự 8 tin nhắn của `CoCAgent._build_input_message_with_prompt`.
3. **Client OpenAI cho dòng GPT-6** trong tagdrive, theo tài liệu OpenAI hiện tại:
   - Responses API, structured output bằng Pydantic (cùng khuôn với `OutputSchema` của repo). Gọi `client.responses.create` với `text.format` = schema strict mà `responses.parse` sẽ gửi, rồi tự kiểm `status` và tự parse: `responses.parse` parse ngay trong SDK nên khi `incomplete` (JSON bị cắt) nó ném lỗi và mất `status` lẫn usage đã tính tiền (đọc code SDK, 2026-11-19);
   - ảnh gửi dạng `input_image` data URL, `detail: "high"`;
   - `reasoning.effort` chỉnh được (mặc định `medium`), `max_output_tokens` chỉnh được (mặc định 25000, vì giới hạn này tính cả token suy luận);
   - không gửi `temperature`, `seed`; `store=False`;
   - xử lý `status == "incomplete"` và refusal (báo lỗi rõ, không ghi nhãn rỗng); thử lại khi 429 / lỗi mạng;
   - ghi usage mỗi lượt (token vào, ra, suy luận) và chi phí ước tính.
   Model mặc định `gpt-6.1-terra`, đổi được bằng tham số.
4. **Nhãn CoC** ghi đúng định dạng của autolabeler: `<out>/<clip_id>/cot_<event_start_timestamp>.yaml`, câu ở `final_content.ego_behavior_schema.effect_on_ego_behavior`, kèm phiên bản prompt, model, usage.
5. **Kiểm tra nhãn** 3 lượt như `scripts/coc_validation_stage`, prompt nguyên văn: 2 s đầu (4 ảnh), 6 s sau (12 ảnh), cả 8 s (16 ảnh), ảnh từ JPG; ghi `coc_eval_stage1_evidence.json`, `coc_eval_stage2_behavior.json`, `coc_eval_stage3_causal.json` cùng tên trường điểm như repo. Không lọc theo ngưỡng (repo và paper đều không có).
6. **Mẫu C dạng thô theo paper** (Eq. 9: quan sát, lý do, hành động), mỗi keyframe một mẫu, t0 = keyframe:
   - quan sát: mẫu B tại t0 (8 camera × 4 ảnh dưới dạng chỉ mục JPG + thời điểm, quỹ đạo quá khứ);
   - lý do: câu CoC, nguồn keyframe, điểm 3 lượt kiểm tra;
   - hành động: quỹ đạo tương lai `ego_future_xyz/rot` **và** 64 × 2 (gia tốc m/s², độ cong 1/m) tính bằng `traj_to_action` của alpamayo2 (import, gói `alpamayo2_super` đã cài editable trong env `tagdrive`), **chưa chuẩn hoá** (mean 0, std 1): bộ số chuẩn hoá nằm trong config checkpoint của model, không có trong repo.
   Không mã hoá thành token, không dựng hội thoại.
7. **Tài liệu bàn giao cho bên train** (`docs/training_handoff.md`): định dạng mẫu C, và các bước bên train phải tự làm: ứng 8 camera VF sang 6 camera của Alpamayo 2 (đề xuất ở vault note `Quy trình B -> C`), chuẩn hoá gia tốc/độ cong bằng bộ số của checkpoint, chia vào `num_bins` thành token, `build_conversation` và tokenizer, cùng các khác biệt so với dữ liệu NVIDIA (camera trước 55°, không có nhóm làn, nhãn CoC 1 câu thay vì 3 phần).

**Non-goals**
- Meta-action nhóm làn và HD map (mentor gợi ý vẽ tay; user quyết định bỏ qua, 2026-11-18). Kéo theo: không có lượt sửa (repair pass).
- Chia train/test (để sau cùng).
- Model local (Qwen), Batch API, chạy hàng loạt nhiều clip.
- Lọc nhãn theo ngưỡng điểm.

## User Stories & Use Cases

- Là intern, tôi chạy `python scripts/run_coc_pipeline.py <processed_clip> --out <dir> --dry-run` để xem danh sách keyframe, số ảnh, token và chi phí ước tính mà **không gọi API**.
- Là intern, tôi chạy lại không có `--dry-run` để gán nhãn, kiểm tra, và ghép mẫu C; chạy lại thì bỏ qua keyframe đã có kết quả (không tốn tiền hai lần).
- Là bên train, tôi đọc `docs/training_handoff.md` và nạp mẫu C mà không cần hiểu pipeline gán nhãn.
- Edge cases:
  - keyframe từ hai nguồn trùng hoặc rất gần nhau;
  - cửa sổ 8 s của keyframe có frame bị mất (clip 28/02 mất lẻ 1 frame ở 4 chỗ của `CAM_P_F`), hoặc mẫu B tại keyframe không hợp lệ;
  - API trả về `incomplete` (hết token suy luận), refusal, hoặc lỗi 429;
  - thiếu `OPENAI_API_KEY`.

## Success Criteria

Trên 2 clip:
- [x] Danh sách keyframe có mốc bắt đầu cut-in từ `CutInTagger` và các keyframe meta-action hợp lệ, mỗi cái có nguồn.
- [x] Mỗi keyframe có YAML với câu CoC không rỗng, đúng khuôn JSON; câu của keyframe cut-in nhắc tới xe cắt vào làn ego (user đọc và đánh giá).
- [x] Mỗi keyframe có đủ 3 file kiểm tra, điểm nằm trong [0, 1].
- [x] Request gửi đi: ảnh độ phân giải gốc, `detail: "high"`, không có `temperature`/`seed`, `store=False` (kiểm bằng unit test với client giả, test không gọi mạng).
- [x] Mẫu C nạp lại được; t0 = keyframe; khoá và shape phần quan sát/hành động giống mẫu B.
- [x] Gia tốc/độ cong (64, 2) hợp lý với quỹ đạo: test đi thẳng đều cho gia tốc ≈ 0, độ cong ≈ 0; trên clip 03/03 gia tốc âm ở đoạn ego giảm tốc.
- [x] Chi phí thật của từng clip được ghi lại; dự kiến dưới $2 cho cả hai.
- [x] `docs/training_handoff.md` có đủ các mục ở goal 7.

## Constraints & Assumptions

**Constraints**
- API key chỉ đọc từ biến môi trường `OPENAI_API_KEY`, hoặc từ file `tagdrive/.env` của user (đã có trong `.gitignore`; CLI nạp bằng `python-dotenv`, không ghi đè biến đã export). Code không ghi key vào file, log, git.
- Gửi ảnh VF ra OpenAI: mentor cho phép (2026-11-18). Chỉ gửi ảnh `CAM_P_F` và text cần cho prompt.
- Data và đầu ra không vào git, vault; đầu ra đặt dưới `VF/data/`.
- Repo tham khảo chỉ đọc. Prompt (CoC và 3 lượt kiểm tra) **copy** vào tagdrive, ghi nguồn `alpamayo-coc-autolabeler@4dda809`: bên train sẽ sửa prompt theo data thật của họ. `traj_to_action` thì **import** từ `alpamayo2_super` (`alpamayo2@5977692`) để giữ đúng phép đổi của model.
- Chạy trên PC cá nhân, conda env `tagdrive` (`openai` 3.51, `pydantic` 2.14).

**Quyết định của user (2026-11-18)**
- Keyframe lấy từ cả meta-action lẫn `CutInTagger`.
- Chỉ làm trên clip có đủ camera: ban đầu 03/03; từ 2026-11-19 clip 28/02 đã đủ 8 camera nên làm cả hai.
- Model `gpt-6.1-terra`; ảnh gốc, `detail: high`.
- Chạy cả 3 lượt kiểm tra nhãn.
- Mẫu C dạng thô như paper, có thêm 64 × 2 gia tốc/độ cong, kèm tài liệu cho bên train.
- Prompt copy vào tagdrive.
- (2026-11-19) Đưa meta-action **ngang** vào prompt (repo không đưa): VF không có nhóm làn, nên đây là gợi ý ngang duy nhất. Bật bằng `feed_lateral_meta_action: true` trong `configs/coc.yaml`; mặc định trong code vẫn như repo. Ghi vào YAML để biết nhãn nào có.
- Client OpenAI viết mới trong tagdrive theo tài liệu hiện tại cho dòng GPT-6.

**Giả định**
- A1. Cửa sổ gán nhãn theo config mặc định của repo: 2 s trước, 6 s sau, 2 Hz, quyết định tại mốc 2–4 s.
- A2. Prompt `coc.py` không cần sửa cho camera 55° (prompt chỉ nói "front-view frames").
- A3. Hệ số token ảnh của `gpt-6.1-terra` là 1.2 như các model khác (trang giá không ghi riêng); chi phí thật đo bằng usage.

## Questions & Open Items

- [x] Mức `reasoning.effort` hợp lý: thử `medium` trên keyframe cut-in trước, xem token suy luận và chất lượng câu rồi mới chạy cả clip.
- [x] Prompt: copy vào tagdrive (user, 2026-11-18), để bên train sửa được.
- [x] Mẫu C có sẵn 64 × 2 gia tốc/độ cong (user, 2026-11-18).
- [x] Keyframe cut-in clip 03/03 = 2.0 s (dời về mốc hợp lệ sớm nhất, ghi mốc gốc 0.90 s): user chốt 2026-11-18.
- [x] Clip 28/02: đã đủ 8 camera (2026-11-19), đưa vào phạm vi.
