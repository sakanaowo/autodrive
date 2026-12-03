---
phase: requirements
title: Requirements & Problem Understanding
description: Web app local cho mentor đi hết khâu data của pipeline: đưa clip VF thô vào, xem kết quả từng bước bằng data thật, duyệt nhãn CoC, xuất mẫu train
---

# Requirements & Problem Understanding

> [!info] Trạng thái
> User duyệt 2026-12-01. Nhánh `feature-web-ui`, tách từ `feature-refactor` (`c51b507`). Mục ghi "(đề xuất của Claude)" là chỗ Claude tự quyết, user chưa xác nhận.

> [!warning] Đã thay bằng web v2
> Giao diện của tài liệu này (danh sách bước, chọn mode khi tạo run, T4, xuất "N mẫu rải đều / tick tay", `pack/`) đã được thay. Xem `2026-12-02-feature-web-ui-v2.md`, gồm cả khối "Đã đổi sau khi triển khai" ở đầu file đó. Backend của v1 (API đọc run, chạy bước, duyệt CoC, nhãn cut-in) vẫn dùng.

## Problem Statement

- Mentor yêu cầu, theo đúng lời trong ghi chép họp:
	- họp 20/11 (timeline 2026-11-20): "Pipeline hoàn chỉnh đối với mỗi phase; đầu vào sẽ là các mảnh data raw như trong các sample hiện tại; đầu ra là các mảnh tương ứng theo yêu cầu mỗi phase", và 3 mẫu data (mỗi phase một) để **mentor tự thử** luồng train như paper. Ô "đưa cho mentor 3 mẫu đó" vẫn chưa xong
	- họp 27/11 (daily 2026-11-28): "cho xem luồng chạy thực tế kèm kết quả (...) lưu kết quả là được, để xem từng bước cụ thể"
- Hiện trạng: pipeline đã có (refactor 30/11): 3 entry script, cây output `data/pipeline/<run>/` có `README.md` từng bước, xem bằng VS Code. Mentor muốn dùng thì phải chạy lệnh và đọc file; không xem được video, timeline đồng bộ với ảnh, và không có chỗ duyệt nhãn ngoài sửa tay `review.yaml`.
- Bản web cũ (`feature-review-ui`, 20/11) đọc bố cục output cũ, đã lưu trữ trên remote (`22790f7`) và không dùng tiếp; web này làm lại từ đầu.

## Goals & Objectives

**Mục tiêu chính**

1. Mentor tự đi hết **khâu data** trên một app chạy local:
	- đưa clip VF thô vào (chọn thư mục trên máy)
	- chạy các bước data của pipeline, xem tiến trình và lỗi
	- xem kết quả từng bước bằng **chính data đó** (ảnh, video, timeline, quỹ đạo, keyframe, câu CoC), không chỉ chữ và số
	- duyệt nhãn CoC (bước P2.4): `ok` / `wrong` / `unsure`, ghi chú, câu sửa; web ghi vào `review.yaml`
	- xuất mẫu train phase 1 và phase 2 để mang đi thử train
	- gán nhãn cut-in của người cho clip mới (T3e), để đo tagger cut-in trên data của mentor (luồng đánh giá mentor giao từ họp 03/11)
2. Dùng được ở hai nơi: **máy của user khi trình bày** và **máy mentor khi bàn giao code**.
3. Là milestone trước slide báo cáo: màn hình và video của web là bằng chứng trực quan cho slide (clip 03/03 xuyên suốt).

**Phạm vi các bước** (user chốt 2026-12-01: web chỉ lo data; train giữ dạng script vì mentor chỉ yêu cầu data)

| Bước | Trong web |
| --- | --- |
| T1 clip chuẩn, T2 meta-action, T3 cut-in, T4 chia tập (mode full) | chạy + xem |
| T3e đánh giá tagger | chạy + xem; **gán / sửa nhãn cut-in của người** bằng form cạnh video |
| P1.1 mẫu lái, P1.2 một mẫu như model nhận | chạy + xem |
| P2.1 keyframe, P2.5 mẫu CoC | chạy + xem |
| P2.2 gán CoC, P2.3 tự kiểm (gọi OpenAI API, tốn tiền) | chạy **chỉ sau khi người bấm xác nhận** trên ước tính chi phí; xem |
| P2.4 người duyệt | khung tạo tự động; **duyệt và ghi trên web** |
| P1.3, P1.4, P1.5, P2.6, P2.7 (train và hình kết quả train) | **không có trong web**; chạy bằng `scripts/phase1.py`, `scripts/phase2.py` |
| Xuất mẫu | trang riêng: tạo `pack/` phase 1, phase 2 |

**Non-goals**
- Train, theo dõi train, hiện kết quả train.
- Phase 0 (chưa có mẫu; trang xuất mẫu ghi rõ là chưa có).
- Nhiều người dùng cùng lúc, đăng nhập, chạy trên server hay internet.

**Anti-goals** (web chạy được mà vẫn coi là hỏng)
- Gọi API tốn tiền khi người chưa bấm xác nhận.
- Làm mất nội dung người đã viết (`review.yaml`, `human_labels/`): web chỉ thay đúng mục người đang sửa.
- Web tự có logic xử lý data riêng, khác với script: kết quả chạy từ web phải giống hệt chạy bằng lệnh.
- Gửi data hay toạ độ ra ngoài, trừ ảnh gửi OpenAI ở P2.2, P2.3 sau khi đã xác nhận.
- Chạy ra kết quả sai mà không báo, vd clip thiếu calibration đúng ngày.

## Approaches

| Cách | Được | Mất | |
| --- | --- | --- | --- |
| **FastAPI + React**: backend trong `tagdrive`, frontend React build sẵn thành file tĩnh, FastAPI phục vụ | vẽ tự do đúng data từng bước (timeline nhiều làn đồng bộ video, quỹ đạo, form duyệt); mentor chỉ cần Python vì frontend đã build sẵn; bản web cũ đã đi đường này | hai ngôn ngữ, nhiều code hơn | **user chọn (2026-12-01)** |
| Streamlit (thuần Python) | nhanh nhất, cài đơn giản | chạy lại cả trang mỗi lần bấm: khó với bước chạy lâu và form duyệt nhiều mục; timeline đồng bộ video phải tự viết component JS | bỏ |
| Báo cáo HTML tĩnh sinh từ cây run | không cần server | không chạy được bước nào, không duyệt được nhãn | bỏ: trái mục tiêu "đưa data raw vào" |

## User Stories & Use Cases

- Là **user khi trình bày**, tôi mở web trên máy mình, chọn run `2026-11-26_smoke`, đi lần lượt từng bước của clip 03/03 và cho mentor xem ảnh, video, timeline, câu CoC, mẫu train.
- Là **mentor sau bàn giao**, tôi cài theo README, trỏ web tới thư mục clip VF mới của tôi, tạo một run, chạy các bước data, xem kết quả, duyệt câu CoC, rồi xuất mẫu train để thử train.
- Là **mentor**, khi tới P2.2 tôi thấy số ảnh, số token và chi phí dự kiến cho từng keyframe trước khi quyết định có gọi API không.
- Là **mentor với clip mới**, tôi xem video ở T3e, đánh dấu từng đoạn xe cắt mặt (start, end, loại xe, vào từ bên nào), lưu, chạy lại T3e và thấy TP / FP / FN, tIoU của tagger trên clip của tôi.
- Là **người duyệt**, tôi xem 16 ảnh đầu vào, câu CoC, phần quyết định và thành phần quan trọng, điểm 3 lượt tự kiểm, rồi chấm và viết câu sửa; lần sau mở lại vẫn thấy đúng những gì đã chấm.

**Trường hợp biên**
- Clip thiếu calibration đúng ngày, thiếu camera, NAV ngắn hơn clip: bước báo lỗi rõ, chỉ ra file thiếu; các bước sau không chạy.
- Bước đã có output: chạy lại phải bấm "ghi đè" (như `--overwrite`).
- Chưa có `OPENAI_API_KEY`: P2.2, P2.3 hiện lý do, không cho chạy; vẫn xem được ước tính.
- Đang chạy một bước thì đóng trình duyệt: bước vẫn chạy tiếp, mở lại thấy tiến trình.
- Clip không có keyframe dùng được: P2.x hiện "0 keyframe" và vì sao từng ứng viên bị bỏ.

## Thiết kế (đề xuất của Claude, chờ user duyệt)

### Màn hình

```
+----------------------------------------------------------------------------------------+
| tagdrive   Run: [2026-11-26_smoke v] [+ Run mới]     Clip: [03/03 v]                     |
+----------------+-----------------------------------------------------------------------+
| Tiền xử lý     |  T3. Tagger cut-in                     [Chạy] [Ghi đè]   chạy 30/11   |
|  T1 clip chuẩn |  Input: T1 (ảnh CAM_P_F, calibration)   Output: tags.jsonl, tracks.csv  |
|  T2 meta-action|  +--------------------------------+  +-----------------------------+  |
|  T3 cut-in   < |  |  video annotated.mp4           |  |  khoảng cách ngang theo t   |  |
|  T3e đánh giá  |  |                                |  |  (lateral)                  |  |
|  T4 chia tập   |  +--------------------------------+  +-----------------------------+  |
| Phase 1        |  timeline: |--meta dọc--|--meta ngang--|==cut-in 0.9-8.8 s==|  ▲ con trỏ |
|  P1.1 P1.2     |                                                                        |
| Phase 2        |  Kiểm tra: 1 tag; so nhãn người: TP 1, tIoU 0.61                        |
|  P2.1 ... P2.5 |                                                                        |
| Xuất mẫu       |  Log: ...                                                              |
+----------------+-----------------------------------------------------------------------+
```

- Thanh trái: các bước theo bảng `steps.json`, trạng thái lấy từ `run.yaml` (`run` / `reuse` / `skipped` / chưa chạy / đang chạy / lỗi).
- Mỗi bước một trang cùng khuôn: mục tiêu một dòng, input, output, nút chạy, **phần vẽ data**, kiểm tra, log.
- Một **trục thời gian chung của clip** (giây, mốc 0 = frame camera đầu) dùng cho mọi bước có thời gian; kéo con trỏ thì ảnh và video nhảy theo.

### Vẽ gì ở từng bước

| Bước | Vẽ |
| --- | --- |
| T1 | lưới 8 camera tại thời điểm con trỏ; ảnh chiếu LiDAR lên camera (`calib_*.jpg`); bảng `quality.json` / `checks.json` |
| T2 | tốc độ, hướng theo thời gian + làn meta-action dọc / ngang trên timeline |
| T3 | `annotated.mp4` đồng bộ timeline; khoảng cách ngang; tag cut-in |
| T3e | video nhãn; tag máy và nhãn người trên cùng timeline; TP / FP / FN, tIoU |
| T4 | bảng clip → ô lưới → tập (không vẽ bản đồ, không gửi toạ độ ra ngoài) |
| P1.1 | chọn mẫu theo t0: 8 camera × 4 frame, quỹ đạo quá khứ / tương lai nhìn từ trên, dải token; thống kê `checks.json` |
| P1.2 | hội thoại dạng chữ, chuỗi token tô màu theo đoạn (ảnh, quá khứ, tương lai, phần tính loss) |
| P2.1 | ứng viên và keyframe trên timeline, lý do bị bỏ |
| P2.2 | mỗi keyframe: 16 ảnh đầu vào, meta-action theo ảnh, câu CoC + quyết định + thành phần; chi phí |
| P2.3 | điểm 3 lượt + lời giải thích của VLM |
| P2.4 | form duyệt (mục dưới) |
| P2.5 | danh sách mẫu (`cot_source`), câu bị bỏ và lý do |

### Chạy bước

- Backend chạy **chính entry script** (`scripts/preprocess.py`, `phase1.py`, `phase2.py`) trong tiến trình con, hiện log theo dòng; không gọi lại logic riêng. Lý do: kết quả giống hệt chạy bằng lệnh; bước lỗi hay treo không kéo sập web.
- Mỗi lúc chỉ chạy một việc (một máy, một người dùng). Trạng thái việc lưu ở file trong thư mục run, nên tắt trình duyệt hay tải lại trang vẫn theo dõi được.
- P2.2, P2.3: nút "Ước tính" chạy `--estimate`, hiện số ảnh, token, chi phí theo keyframe; nút "Gọi API" chỉ bật sau khi có ước tính và có key; chạy với `--api`.

### Run và clip mới

- "Run mới": chọn mode (`smoke` / `full`, giải thích ngắn: chỉ khác ở T4 và pack), chọn clip; tên run theo quy ước `<ngày>_<mode>[_b..]`.
- "Thêm clip": nhập đường dẫn thư mục clip thô trên máy; web kiểm cấu trúc (8 `CAM_P_*`, CSV NAV, calibration) rồi tạo **symlink** trong `data/raw/` (không chép 0.7–1.4 GB).

### Duyệt nhãn (P2.4)

- Một keyframe một thẻ: 16 ảnh đầu vào, câu VLM, quyết định, thành phần quan trọng, điểm tự kiểm; form `verdict`, `note`, `corrected_coc`, tên người duyệt.
- Lưu **từng mục** khi bấm lưu: đọc `review.yaml` mới nhất, chỉ thay đúng mục (clip, keyframe) đó, giữ nguyên mọi mục khác và phần chú thích đầu file, ghi qua file tạm rồi đổi tên (không bao giờ để file dở dang). Sau khi lưu, cập nhật ghi chú P2.4 trong `run.yaml` ("x/y câu đã duyệt").
- Web ghi vào file của người ở đúng hai chỗ: `review.yaml` (P2.4) và `human_labels/<clip>.yaml` (T3e); mọi chỗ khác chỉ đọc. Code pipeline vẫn giữ quy tắc không ghi đè hai file này.

### Gán nhãn cut-in của người (T3e)

```
video clip (tua, dừng, xem từng frame)                  t = 3.03 s
Đoạn cut-in 1:  start [3.03] [lấy t]   enter [4.77] [lấy t]   end [7.80] [lấy t]
                loại [car v]  vào từ [right v]  [ ] đã chuyển động khi mới xuất hiện   ghi chú [....]
[+ thêm đoạn]                                         [Lưu]  → human_labels/<clip>.yaml
```

- Form đơn giản cạnh video, không kéo thả trên timeline. Trường theo `LABEL_TEMPLATE` (`tagdrive.evaluate`) và guideline `docs/labeling/cut_in.md`.
- Lưu cùng cách với duyệt CoC (đọc mới nhất, thay đúng đoạn, ghi qua file tạm). Lưu xong gợi ý chạy lại T3e.

### Xuất mẫu

- Chọn phase (1 hoặc 2) và mẫu: tất cả, hoặc N mẫu rải đều, hoặc tick tay.
- Tạo bằng `pack_phase1` có sẵn: thư mục tự chứa (ảnh, calibration, `dataset.json`, `samples.jsonl`, `arrays/`), kèm một dòng hướng dẫn đọc bằng `Phase1Collator` (`docs/training_handoff.md`).
- Phase 0: ghi "chưa có mẫu".

### Chỗ phải sửa ở script để web gọi được (đề xuất của Claude)

- P1.2 đang ghi cứng mẫu clip 03/03, t0 2.0 s (`SHOW_SAMPLE`): thêm tham số chọn (clip, t0) cho entry script; với clip mới mặc định lấy keyframe đầu tiên, không có thì giữa clip.
- `--estimate` của P2.2 đang in chữ: thêm đầu ra dạng JSON để web đọc.
- T3e với clip chưa có nhãn người: hiện "chưa có nhãn người" và đường dẫn file mẫu để điền tay, không coi là lỗi.

## Success Criteria

- [x] Mở web trên run `2026-11-26_smoke`: xem được mọi bước trong phạm vi bằng data thật của clip 03/03 (video T3, timeline, 8 camera, quỹ đạo, 16 ảnh CoC). Kiểm bằng trình duyệt ở task 7, 8, 9, 10, 11, 12 trên run thật (T3 video và timeline, P2.1, P2.2/P2.4 có 16 ảnh); test `test_coc_list_has_16_frames`. Quỹ đạo và 8 camera: task 9 (mẫu P1.1). Tôi không mở lại trình duyệt ở task 14.
- [x] Tạo run mới với một clip từ đường dẫn bất kỳ, chạy hết các bước rẻ trên web; output giống hệt chạy cùng các bước bằng lệnh (so bằng hash như đợt refactor). Task 11 report: chạy t1 t2 t3 p1.1 p1.2 p2.1 như một job web, 762/764 file giống hệt, 2 file chỉ khác dấu thời gian `created`; test thêm clip `test_add_clip_*` (task 11).
- [x] P2.2, P2.3 không thể gọi API khi chưa có ước tính và chưa bấm xác nhận (có test). `tests/test_server_jobs.py`: `test_api_without_estimate_is_400`, `test_api_stale_hash_is_400`, `test_api_wrong_total_is_400`, `test_api_unknown_cost_is_400`, `test_api_only_for_paid_steps`.
- [x] Duyệt một câu trên web: `review.yaml` chỉ đổi đúng mục đó; P2.5 chạy lại dùng câu mới; mở lại web thấy đúng kết quả (có test cho phần ghi). `test_put_wrong_with_correction_updates_entry_and_note`, `test_put_invalid_is_422_and_file_unchanged` và test splice của `save_review_entry` (ruling R5, task 10). P2.5 dùng câu sửa: phần lõi có từ trước (refactor); web gọi lại bằng job p2.5. Chuỗi review → P2.5 có test `test_review_to_p2_5_flow` (`tests/test_server_final.py`): PUT câu sửa qua web, gọi hàm `p2_5_samples` trực tiếp (không qua job: job là subprocess cần config tokenizer quỹ đạo thật trong `data/hf`), rồi `cot_source == "human_corrected"` và `cot` đúng câu sửa. Mỗi lần ghi `review.yaml` có bản sao ở `.history/` và bị từ chối (409) khi đang có job.
- [x] Clip thiếu calibration: T1 báo lỗi rõ, không có output dở. Tự kiểm ở task 14 trên bản scratch (calibration có `valid_to` 2026-03-01, clip ngày 03/03): `preprocess.py t1` dừng với `ValueError: no extrinsics period covers 2026-03-03`, không có file clip chuẩn (chỉ README khung của run). Lỗi là traceback Python có câu rõ, không phải thông báo gọn. Trang Thêm clip chặn trước: `test_check_raw_clip_calibration_without_period_for_date`, `test_add_clip_calibration_gap_makes_no_symlink`.
- [x] Gán hai đoạn cut-in cho một clip trên web: `human_labels/<clip>.yaml` đúng định dạng `LABEL_TEMPLATE`, phần chú thích đầu file còn nguyên; chạy lại T3e ra TP / FP / FN (có test cho phần ghi). `test_put_two_segments_then_get`, `test_t3e_job_allows_overwrite`, `test_save_archives_previous_file_and_never_overwrites_history`. Chú thích đầu file giữ; chú thích trong thân file không giữ trong file mới, bản cũ ở `.history/` (ruling R6).
- [x] Xuất pack phase 1 và phase 2; pack đọc được bằng `Phase1Collator` trên thư mục khác. `test_collator_reads_the_pack` (phase 2; bỏ qua nếu thiếu file Qwen3-VL trong `data/hf`; chạy trong env `tagdrive` ở lần pytest 404 test). Pack trỏ config tokenizer quỹ đạo về `data/hf/`, README ghi máy train cần `data/hf/`.
- [x] Cài theo README trên một môi trường sạch (chỉ Python, không Node) và mở được web. Task 14 vòng 2: conda env Python 3.12 mới, chỉ `pip install -e ".[web]"` (không torch: server không import torch, test `test_server_import_does_not_load_torch`), `serve_web.py --data <scratch> --port 8765`: `/` trả index.html có thẻ script, `/api/runs` và `/api/runs/2026-11-26_smoke` trả dữ liệu, `/steps/T1/files` trả 422 "clip is required" (đúng: cần tham số clip). Chưa chạy các bước trong env này (cần extras khác).
- [x] Test cũ (279) vẫn qua. `pytest -q` toàn bộ: 404 passed (gồm 279 cũ).

## Constraints & Assumptions

- **Thời gian:** ~1 tuần, chia với slide; web phải xong trước. Ưu tiên: xem run có sẵn → duyệt nhãn CoC → chạy bước + run mới → xuất mẫu → gán nhãn cut-in (T3e).
- **Chạy local:** chỉ nghe `127.0.0.1`; không đăng nhập.
- **Đường dẫn:** không ghi cứng; data root lấy từ `$TAGDRIVE_DATA` (mặc định `VF/data`); key OpenAI từ `OPENAI_API_KEY` hoặc `tagdrive/.env`.
- **Tên máy đọc** (thư mục, file, khoá, API) bằng tiếng Anh snake_case; chữ hiện trên giao diện bằng tiếng Việt.
- **Không gửi data ra ngoài** trừ P2.2, P2.3 sau xác nhận (OpenAI, `store=False`). Không thư viện hay font tải từ CDN lúc chạy (frontend build sẵn, chạy offline được).
- Bước nặng: T3 (YOLO) chạy được trên CPU nhưng chậm hơn; máy có GPU nhanh hơn.
- Giả định: máy mentor là Linux, có conda (chưa hỏi).

## Bàn giao cho mentor (ghi vào README khi bàn giao)

User yêu cầu ghi lại (2026-12-01):
- Phải có hướng dẫn cài: conda env, `alpamayo2` (`pip install -e`), file tokenizer / processor Qwen3-VL (`data/hf/`), config `Alpamayo2-Super`, weights YOLO (`data/weights/yolo11s.pt`).
- Gọi API dùng **key OpenAI của mentor**.
- Mentor tự đưa clip mới của họ vào được (trang "Thêm clip").
- Gửi mã nguồn cho mentor không vướng vấn đề data, vì data vốn ở phía mentor.
- Thêm: calibration dùng chung theo xe, chia kỳ theo ngày (`*_Extrinsics_By_Dates.json`; VF6_01 hiện có một kỳ 28/02–19/03); clip của xe khác hoặc ngoài kỳ thì T1 báo lỗi; cách chạy các bước train bằng script (máy có GPU).

## Questions & Open Items

- [x] Duyệt toàn bộ phần "Thiết kế" (user, 2026-12-01).
- [x] Gán nhãn cut-in của người trên web: **làm**, bản form cạnh video, cuối thứ tự ưu tiên (user, 2026-12-01).
