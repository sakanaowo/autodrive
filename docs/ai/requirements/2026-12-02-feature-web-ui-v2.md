---
phase: requirements
title: Requirements & Problem Understanding
description: Làm lại giao diện web tagdrive theo kiểu Kubeflow Pipelines cho người xem là mentor kiểu PM; giữ backend của bản v1
---

# Requirements & Problem Understanding

> [!info] Trạng thái
> User duyệt 2026-12-02 (gồm cả hai đề xuất ở mục cuối). Nhánh `feature-web-ui-v2`, tách từ `feature-web-ui` (`7343e7d`). Mọi quyết định dưới đây đã chốt với user trong phiên 01–02/12, trừ các mục ghi "(đề xuất của Claude)".

> [!warning] Đã đổi sau khi triển khai (đợt sửa thiết kế 02–03/12, gộp qua PR #6, #7, #8)
> Các mục dưới đây của tài liệu này không còn đúng. Hành vi hiện tại:
> - **T4 không còn trong data pipeline.** Việc chia train / val / test làm lúc train (P1.3, P2.6) bằng `configs/split.yaml`, và `dataset.json` không còn trường `split`.
> - **Data pipeline không còn chế độ smoke / full.** Hộp Run mới không có ô chọn chế độ, và web không hiện chữ smoke / full. Run tạo từ web có id `<ngày>_full[_b..]`, hiện là "dd/mm · N clip". Chế độ train là tham số `--mode smoke|full` của bước train, mặc định `smoke`.
> - **Cạnh trên canvas** gồm rút gọn bắc cầu cộng mọi cạnh `needs` có nguồn khác T1. Các bước kiểm tra nằm trên hàng chính: P1.1 → P1.2 → E1, và P2.2 → P2.3 → P2.4 → P2.5 → E2.
> - **P1.2 kiểm cấu trúc mọi mẫu** (`all_samples_valid`). E1 chỉ xuất được khi P1.2 đạt, không thì server trả 409 kèm lý do. P2.4 cần P2.3.
> - **E1, E2 luôn xuất toàn bộ mẫu** vào thư mục người dùng chọn: không còn "N mẫu rải đều" hay tick tay. Mọi lần xuất được ghi vào `data/exports/index.jsonl`.
> - **Chọn thư mục** (thêm clip, đích xuất) dùng hộp thoại gốc của hệ điều hành: zenity / kdialog / tkinter trên Linux, tkinter trên Windows. Hộp chọn trong app chỉ dùng khi không mở được hộp thoại gốc.
> - **API:** P2.3 có token và chi phí riêng. P2.2 có thẻ "Tổng API phase 2". Bước dùng lại thì ghi "Chi phí lần gọi gốc (dd/mm)".
> - **Tab Tổng quan** của mọi node mở đầu bằng mục tiêu và dòng "Đầu vào → Đầu ra".

## Problem Statement

- Bản web v1 (`feature-web-ui`, 14 task, requirements `2026-12-01-feature-web-ui.md`) đủ chức năng: chạy bước, cổng API, duyệt CoC, gán nhãn cut-in, xuất mẫu. User đánh giá **UI/UX không đạt**.
- Người xem khó nhất là mentor kiểu PM: đã nghe tổng quan quy trình, nhưng nhìn màn hình thì không hiểu.
	- Màn hình không nói rõ mục tiêu của nó là gì.
	- Ảnh và file bị dồn vào một khung. Ví dụ clip 03/03 ở một bước có 22 file trong một khung co giãn.
	- Không rõ mỗi thành phần trên màn hình biểu diễn điều gì.
	- Nhiều dòng chữ giải thích (ví dụ "video camera trước → các đoạn cut-in") gây nhiễu.
	- Trông không chuyên nghiệp.
	- Danh sách bước bên trái không cho thấy luồng dữ liệu.
- Web v1 có các câu kết luận do người viết (ví dụ "Tagger bắt đúng cut-in duy nhất"). Trên một run data mới, không có ai ở đó để đánh giá như vậy.

## Goals & Objectives

**Mục tiêu chính**

1. **Canvas tổng quan** kiểu Kubeflow Pipelines. Đây là **định nghĩa của pipeline dữ liệu**, chung cho mọi run, không gắn với run hay clip nào.
2. **Chế độ run:** cùng canvas đó, node mang màu trạng thái của một run.
3. **Panel node:** bấm vào một node thì mở chi tiết của bước, đi từ mục tiêu xuống chi tiết.
4. **Kết quả chỉ gồm số đo do máy tính ra** và **kiểm tra theo quy tắc, ngưỡng cố định**. Không có câu kết luận. Đánh giá của người chỉ hiện ở nơi người đã ghi (`review.yaml`, `human_labels/`).
5. **Song ngữ VI / EN.** Tên node dùng thuật ngữ chuyên nghiệp ở cả hai ngôn ngữ. Thuật ngữ có chú giải dạng popup, nội dung theo ngữ cảnh.
6. **Giữ đủ chức năng của v1.** Bàn giao code để mentor chạy được trên clip mới của họ.

**Không làm (non-goals)**

- Train và kết quả train trên web: bỏ hẳn khỏi canvas. Script train vẫn giữ ngoài web. Kết quả smoke train chỉ dùng làm bằng chứng trong slide.
- Cài Kubeflow thật (cần Kubernetes): chỉ học cách trình bày.
- FiftyOne: các màn video và timeline của v1 đã đủ dùng.
- So sánh hai run.
- Nội dung Phase 0: chỉ có một ô giữ chỗ "Chưa thực hiện".

## User Stories & Use Cases

- **Mentor kiểu PM**, mở web lần đầu: canvas cho thấy pipeline có 4 khối, mỗi khối nhằm làm gì, và các bước nối với nhau ra sao, mà không cần đọc đoạn văn nào.
- **Mentor kiểu PM**, khi xem một run: nhìn màu node biết bước nào đã chạy, bước nào có kiểm tra không đạt, bước nào đang chờ người. Bấm vào một bước thì thấy số đo và các dòng Đạt / Không đạt.
- **Mentor kỹ thuật:**
	- tạo run mới từ clip thô của mình;
	- chạy các bước dữ liệu và xem dữ liệu thật của từng bước;
	- duyệt câu CoC, gán nhãn cut-in;
	- xuất bộ dữ liệu.
- **User**, khi trình bày: đi theo canvas từ trái sang phải; với mỗi bước, mở tab Dữ liệu để chiếu video hoặc ảnh.

## Thiết kế

### 1. Canvas tổng quan (định nghĩa pipeline)

- Vẽ bằng **React Flow** (`@xyflow/react`, MIT). Node có vị trí cố định theo làn, được kéo và zoom khung nhìn, không sửa đồ thị.
- **Bốn làn từ trên xuống.** Đầu mỗi làn là tên khối và một dòng mục tiêu:

| Làn | VI | EN | Mục tiêu (VI / EN) |
| --- | --- | --- | --- |
| 0 | Phase 0 | Phase 0 | Dữ liệu hiểu ngữ cảnh / Scene understanding data (chưa thực hiện) |
| 1 | Tiền xử lý dữ liệu | Data curation | Log thô → clip chuẩn hoá có nhãn / Raw logs → labeled, standardized clips |
| 2 | Phase 1 | Phase 1 | Dữ liệu học lái / Trajectory data |
| 3 | Phase 2 | Phase 2 | Dữ liệu suy luận / Reasoning data |

- **Node.** Mỗi thẻ có tên, mục tiêu ngắn, mã bước nhỏ ở góc, và biểu tượng chi phí: API có chi phí hoặc người thực hiện. Giới hạn chữ: tên tối đa khoảng 4 từ, mục tiêu tối đa khoảng 6 từ.

| ID | VI | EN | Mục tiêu VI | Mục tiêu EN | Biểu tượng |
| --- | --- | --- | --- | --- | --- |
| `raw` | Dữ liệu thô | Raw clips | Clip VF từ xe | VF vehicle logs | |
| T1 | Nạp và đồng bộ dữ liệu | Ingestion and sync | Đồng bộ cảm biến, hiệu chuẩn | Sensor sync, calibration | |
| T2 | Gán nhãn meta-action | Ego meta-action tagging | Hành vi xe ego theo thời gian | Ego behavior over time | |
| T3 | Gán nhãn tình huống | Scenario tagging | Đã triển khai: cut-in | Implemented: cut-in | |
| T3e | Đánh giá gán nhãn tình huống | Scenario tagger evaluation | So với nhãn của người | Against human labels | người |
| T4 | Phân chia tập dữ liệu | Dataset split | Train, val, test theo khu vực | Train, val, test by region | |
| P1.1 | Tạo mẫu huấn luyện | Sample generation | Ảnh và quỹ đạo tại t0 | Images and trajectory at t0 | |
| P1.2 | Kiểm tra mẫu đầu vào | Sample inspection | Đúng như model nhận | Exactly as the model sees it | |
| E1 | Xuất bộ dữ liệu | Dataset export | Gói mẫu phase 1 | Phase 1 sample pack | sản phẩm bàn giao |
| P2.1 | Chọn keyframe | Keyframe selection | Thời điểm xe ra quyết định | When the ego decides | |
| P2.2 | Gán nhãn CoC tự động | CoC auto-labeling | VLM viết lý giải | VLM writes the reasoning | API |
| P2.3 | Kiểm định nhãn tự động | Auto-label validation | VLM chấm 3 lượt | VLM scores in 3 passes | API |
| P2.4 | Kiểm duyệt bởi người | Human QA | Duyệt, loại, sửa câu | Approve, reject, correct | người |
| P2.5 | Tạo mẫu CoC | CoC sample generation | Lý giải và quỹ đạo | Reasoning and trajectory | |
| E2 | Xuất bộ dữ liệu | Dataset export | Gói mẫu phase 2 | Phase 2 sample pack | sản phẩm bàn giao |

- Cuối làn Phase 1 và Phase 2 có thêm một ô viền đứt "Huấn luyện · Ngoài phạm vi" ("Training · Out of scope"), không bấm được.
- **Mũi tên phụ thuộc** lấy từ `needs` trong `tagdrive.pipeline.steps`, bỏ các bước train:
	- `raw` → T1, T3
	- T1 → T2, T4, P1.1, P2.1, P2.2, P2.3, P2.5
	- T2 → P2.1, P2.2
	- T3 → T3e, P2.1
	- T4 → P1.1, P2.5
	- P1.1 → P1.2, E1
	- P2.1 → P2.2
	- P2.2 → P2.3, P2.4, P2.5
	- P2.4 → P2.5
	- P2.5 → E2
- **Giảm nhiễu mũi tên** (đề xuất của Claude): mũi tên mặc định nhạt. Khi chọn một node, các mũi tên vào và ra của node đó được tô đậm.
- **Chú giải:** dùng biểu tượng cho API có chi phí, người thực hiện, sản phẩm bàn giao, và viền đứt cho phần ngoài phạm vi.

### 2. Chế độ run

- **Thanh trên cùng:** ô chọn run và nút "Run mới".
	- Chưa chọn run: canvas ở dạng định nghĩa.
	- Đã chọn run: cùng canvas, nhưng node mang màu trạng thái.
- **Trạng thái node:**
	- Đã chạy
	- Dùng lại (từ output cũ)
	- Đang chạy
	- Lỗi
	- Chưa chạy
	- Chờ người: P2.4 còn câu chưa duyệt, hoặc T3e còn clip chưa có nhãn người
	- Không áp dụng: bước không có trong mode của run, ví dụ T4 ở mode smoke
- Node nào có kiểm tra không đạt thì mang một huy hiệu nhỏ ghi số lượng kiểm tra không đạt.
- Mã run và tên file vẫn để nguyên dạng máy (tiếng Anh).

### 3. Panel khi chọn một node

Canvas thu nhỏ sang bên trái, panel chiếm phần lớn màn hình.

**Ở canvas định nghĩa (chưa chọn run)**, panel chỉ cho biết bước đó là gì:
- mục tiêu;
- đầu vào và đầu ra, ghi bằng tên artifact;
- các kiểm tra (quy tắc và ngưỡng);
- các số đo sẽ hiện;
- nguồn trong paper, nếu có.

**Ở chế độ run:**
- **Đầu panel:** tên bước, mã bước, trạng thái, và đúng **một** nút hành động chính.
- **Tab Tổng quan** (mặc định):
	- thẻ số đo;
	- bảng kiểm tra gồm các cột: Kiểm tra, Ngưỡng, Kết quả, Đạt / Không đạt;
	- một dòng nguồn, ví dụ "Alpamayo-R1 §4.2 · Ngưỡng: configs/prep.yaml".
- **Tab Dữ liệu:**
	- ô chọn clip và một hình hoặc video chính;
	- mỗi hình có một dòng chú giải màu;
	- các màn của v1 được đặt lại vào đây.
- **Tab Kỹ thuật:** đầu ra gom theo loại (chỉ hiện số loại và số file cho tới khi mở ra), tham số, log. Mặc định gập lại.

Nội dung của từng node:

| Node | Kiểm tra (Đạt / Không đạt) | Số đo | Tab Dữ liệu | Nút chính | Nguồn |
| --- | --- | --- | --- | --- | --- |
| `raw` | | Số clip thô, ngày, xe | Danh sách clip thô và kết quả kiểm tra thư mục | Run mới | |
| T1 | Ba dòng, mỗi dòng đạt khi không có đoạn vi phạm: định vị (std vị trí ≤ 0.1 m và std hướng ≤ 0.5°, loại khoảng `nav_poor`); chênh tốc độ NAV và CAN ≤ 0.5 m/s, chỉ tính khi kéo dài ≥ 1 s (`speed_mismatch`); khoảng cách giữa hai frame liên tiếp mỗi camera ≤ 1.5 chu kỳ (`camera_gap`). Ngưỡng đọc từ `quality.json` (gốc ở `configs/prep.yaml`) | Số clip, số t0 hợp lệ, số đoạn chất lượng kém, tổng thời lượng | Lưới 8 camera tại thời điểm t; thanh thời gian tô các đoạn chất lượng kém; ảnh chiếu LiDAR kiểm calibration | Chạy | |
| T2 | Mọi thời điểm trong clip có đúng một nhãn dọc và một nhãn ngang, không có khoảng trống | Số đoạn dọc, số đoạn ngang, tỉ lệ thời gian mỗi nhãn | Timeline meta-action và đồ thị tốc độ | Chạy | Alpamayo-R1 §4.3.2, Bảng 5 |
| T3 | | Số đoạn cut-in, số track, thời lượng mỗi đoạn | Video `CAM_P_F` có khung track, đồng bộ timeline; đồ thị khoảng cách ngang | Chạy | Alpamayo-R1 §4.2, Bảng 3 |
| T3e | (Chưa có ngưỡng; mentor đặt sau) | TP, FP, FN, precision, recall, tIoU trung bình, độ lệch start, độ lệch end, số clip chưa có nhãn người | Video nhãn kèm form gán nhãn cut-in của người (v1) | Chạy lại | Định nghĩa mốc: Alpamayo-R1 Bảng 3 |
| T4 (chỉ mode full) | Tập train, val, test đều có ít nhất một clip | Số clip và số mẫu mỗi tập | Bảng clip theo tập | Chạy | |
| P1.1 | | Số mẫu tạo ra; số mẫu bị bỏ theo lý do (gồm "token ngoài biên"); độ lệch giải mã token (trung vị, lớn nhất) | Một mẫu: 8 camera × 4 frame, quỹ đạo (quá khứ, tương lai, giải mã), dải token | Chạy | |
| P1.2 | Số token tính loss = 130 (128 quỹ đạo + 2 token mở/đóng) | Tổng số token, số token ảnh | Hội thoại tô màu theo vai, dải token, ảnh đầu vào và đáp án | Chạy | |
| E1 | | Số mẫu, dung lượng | Chọn tất cả / N mẫu rải đều / tick tay, đường dẫn kết quả | Xuất | |
| P2.1 | | Số keyframe, số ứng viên bị loại kèm lý do | Keyframe trên timeline, danh sách ứng viên bị loại | Chạy | Alpamayo-R1 §4.2, Bảng 3 |
| P2.2 | | Số câu, số token, chi phí (USD) | Thẻ mỗi keyframe: 16 ảnh, meta-action, câu CoC, quyết định, thành phần | Ước tính chi phí → Gọi API | Alpamayo-R1 §4.3.2 |
| P2.3 | (Không quy điểm thành Đạt: đã có câu sai mà điểm vẫn 0.80–0.98) | Điểm 3 lượt: bằng chứng, hành vi, nhân quả | Điểm và giải thích từng keyframe | Ước tính chi phí → Gọi API | Alpamayo-R1 §4.3.3 |
| P2.4 | | Đã duyệt x/y; số ok, wrong, unsure; số câu có câu sửa | Form duyệt (v1) | Tạo khung duyệt | Alpamayo-R1 §4.3.1, Bảng 4 |
| P2.5 | | Số mẫu; số mẫu bị bỏ theo lý do (câu bị loại, token ngoài biên); nguồn câu (VLM duyệt ok / người sửa); độ lệch giải mã | Bảng mẫu, chi tiết mẫu và câu CoC | Chạy | |
| E2 | | Số mẫu, dung lượng | Như E1 | Xuất | |

### 4. Run mới và clip dữ liệu thô

- Chỉ có **một nút "Run mới"**. Hộp thoại gồm:
	- **danh sách "Clip dữ liệu thô"** đang có trong `data/raw/` để tick chọn;
	- **ô "Thêm thư mục clip"** để đưa clip mới vào. Web kiểm tra đủ 8 `CAMERA/CAM_P_*`, CSV NAV trong `OTHERS`, và calibration có kỳ phủ ngày của clip, rồi tạo symlink. Logic này giữ nguyên từ v1;
	- **chọn mode** smoke / full, kèm một dòng giải thích khác biệt.
- Mã run tự sinh theo quy ước `<ngày>_<mode>[_b..]`.

### 5. Ngôn ngữ và chú giải

- **Mọi chữ trên giao diện** nằm trong từ điển `vi` / `en`.
	- Mặc định tiếng Việt. Nút chuyển VI / EN đặt trên thanh trên cùng, và trình duyệt nhớ lựa chọn.
	- Tên máy (thư mục, file, mã bước, mã run) không dịch.
- **Thuật ngữ** được gạch chân chấm. Đưa con trỏ vào thì hiện popup định nghĩa ngắn. Nội dung popup đổi theo node đang xem:
	- `t0` ở phase 1: thời điểm cắt mẫu, cách nhau 0.1 s.
	- `t0` ở phase 2: thời điểm keyframe, lúc xe ra quyết định.
	- Các thuật ngữ khác: keyframe, meta-action, CoC, ego, token, token ngoài biên, track, tIoU, TP / FP / FN, VLM, calibration, smoke / full.

### 6. Phong cách

- Một hệ màu và token thiết kế thống nhất: một bảng màu cho trạng thái, chữ tối đa 2 độ đậm, thẻ và khoảng trắng.
- Màn hình chính không có đoạn văn. Chữ giải thích dài chỉ xuất hiện trong popup thuật ngữ.
- Không có câu kết luận nào do người viết sẵn.

## Thay đổi ở pipeline và backend

- **P1.1 và P2.5 tự động bỏ mẫu có token ngoài biên.** Token ngoài biên là token bị ép về ô đầu hoặc ô cuối của khoảng mã hoá, ở bất kỳ token quá khứ hay tương lai nào.
	- Mẫu bị bỏ được ghi vào danh sách mẫu bị bỏ với lý do `saturated_tokens`.
	- Run hiện tại có 0 token ngoài biên, nên output không đổi.
- **Báo cáo bước `tagdrive.pipeline.report`:**
	- Hàm `step_report(run, step_id) -> {"metrics": [...], "checks": [...]}`, tính từ output của bước.
	- Mỗi check có dạng `{key, value, threshold, op, passed}`, mỗi metric có dạng `{key, value, unit}`.
	- Khoá viết bằng tiếng Anh; nhãn hiển thị dịch ở frontend.
	- Đây là nguồn số liệu duy nhất cho web (và sau này cho slide).
- **API mới:**
	- `GET /api/pipeline`: làn, node, mũi tên (không có bước train).
	- `GET /api/runs/{id}/report`: trạng thái và `step_report` của mọi bước trong run.
- **Giữ nguyên từ v1:**
	- job runner một slot;
	- cổng API (ước tính, hash keyframe, xác nhận đúng tổng);
	- ghi file của người: splice `review.yaml`, form nhãn, `.history/`;
	- xuất mẫu;
	- frame, video H.264, timeline, mẫu;
	- kiểm Host;
	- import torch lười (chỉ khi train).
- **Frontend viết lại.** Các thành phần dùng lại: Timeline, SyncedVideo, CameraGrid, TrajectoryPlot, TokenStrip, ConversationView, form duyệt, form nhãn cut-in, ApiConfirm, phần xuất mẫu. Chúng được đặt vào tab Dữ liệu theo bảng ở mục 3.

## Success Criteria

- [x] Canvas định nghĩa có đủ 4 làn, 15 node, các mũi tên ở mục 1, ô "Huấn luyện · Ngoài phạm vi", và không có node train.
  Các test `test_nodes_and_lanes`, `test_get_pipeline`, `test_edges`, `test_no_training` trong `tests/test_pipeline_graph.py` xác nhận cấu trúc và API. Canvas ở commit `ae51f72` đã được kiểm tay trên bản chép, 2026-12-02 (ledger Task 7).
- [x] Chọn run `2026-11-26_smoke`: mọi node có màu trạng thái đúng với `run.yaml`; T4 là "Không áp dụng" (mode smoke).
  `test_report_route` và `test_smoke_t4_na` trong `tests/test_server_report.py` xác nhận trạng thái qua API trên fixture. Kiểm tay trên bản chép, 2026-12-02 (ledger Task 8, `50ff884`): tiền xử lý, P1.1, P1.2, P2.1, P2.5 "Đã chạy"; P2.2–P2.4 "Dùng lại"; T4 "Không áp dụng"; E1, E2 "Chưa chạy".
- [x] P1.1 và P2.5 bỏ mẫu có token ngoài biên và ghi lý do (có test).
  Các test `test_phase1_drops_saturated_sample` và `test_phase2_drops_saturated_sample` trong `tests/test_export_saturated.py` xác nhận cả hai bước (commit `9c03fdc`).
- [x] Mọi chức năng v1 vẫn chạy và vẫn qua test cũ: Run mới với thư mục clip mới, chạy bước, ước tính và gọi API có xác nhận, duyệt CoC, gán nhãn cut-in, xuất bộ dữ liệu.
  Các test `test_add_clip_symlinks_and_never_copies`, `test_create_run`, `test_job_runs_and_logs`, `test_estimate_runs_phase2_script`, `test_api_confirmed_starts_with_api_flag` (job giả), `test_put_wrong_with_correction_updates_entry_and_note`, `test_put_two_segments_then_get`, `test_phase1_n_is_readable_elsewhere`, `test_phase2_keeps_cot_and_everything_by_default` đều qua. Duyệt CoC, gán nhãn, tạo run, chạy bước, ước tính và xuất E1 đã được kiểm tay trên bản chép, 2026-12-02 (ledger Tasks 9–10, `e7d36a1`, `b344960`).
- [x] Cài sạch không cần Node.
  Controller kiểm 2026-12-02: conda env mới Python 3.12, `pip install -e ".[web]"`, chạy `scripts/serve_web.py` với PATH không có Node; `/`, `/api/pipeline`, `/api/runs/<id>/report` đều trả 200; đã xoá env.
- [x] Toàn bộ test qua. Task 11 chạy `/home/sakana/miniconda3/envs/tagdrive/bin/python -m pytest` ngày 2026-12-02, kết quả 490/490.

## Constraints & Assumptions

- Giữ nguyên ràng buộc của v1:
	- chỉ chạy local, nghe `127.0.0.1`, kiểm Host;
	- frontend build sẵn, chạy được khi không có mạng (React Flow nằm trong bản build);
	- tên máy bằng tiếng Anh snake_case;
	- không gửi data ra ngoài, trừ P2.2, P2.3 sau khi xác nhận;
	- code không bao giờ ghi đè `review.yaml` và `human_labels/`.
- Thời gian: làm xong toàn bộ web trước slide, gồm cả bàn giao để mentor chạy trên clip mới.
- Merge: khi xong, `feature-web-ui-v2` merge fast-forward vào `feature-refactor`, rồi `feature-refactor` vào `dev` (kiểm ngày 02/12: ba nhánh nằm trên một đường thẳng).

## Bàn giao cho mentor

- README giữ phần bàn giao của v1: conda, `.[web]` không cần torch, extras đầy đủ để chạy bước, `alpamayo2`, `data/hf`, YOLO, ffmpeg, key OpenAI của mentor, calibration theo kỳ ngày, lệnh train bằng script.
- Cập nhật phần hướng dẫn dùng theo giao diện mới: canvas, chế độ run, panel ba tab, Run mới.

## Questions & Open Items

- [x] Tham khảo Kubeflow, không cài; không dùng FiftyOne (user, 01/12).
- [x] Canvas chung cho mọi run, ít chữ, không kết luận chủ quan (user, 01/12).
- [x] Bỏ train khỏi canvas; T3 đổi thành "Gán nhãn tình huống" (user, 01/12).
- [x] React Flow; nhánh `feature-web-ui-v2`; làm xong toàn bộ web (user, 02/12).
- [x] P1.1 và P2.5 không đặt ngưỡng cho độ lệch giải mã; bỏ mẫu có token ngoài biên (user, 02/12).
- [x] Gộp "Thêm clip" vào hộp thoại "Run mới"; gọi là "Clip dữ liệu thô" (user, 02/12).
- [x] Mũi tên mặc định nhạt, tô đậm theo node đang chọn; node `raw` ở đầu canvas (user duyệt 02/12).
