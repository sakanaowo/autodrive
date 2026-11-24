---
phase: requirements
title: Requirements & Problem Understanding
description: Web local trực quan hoá luồng dữ liệu của pipeline tagdrive (clip, tag, keyframe, nhãn CoC, mẫu B/C) và duyệt nhãn VLM
---

# Requirements & Problem Understanding

## Problem Statement

- Đầu ra của pipeline nằm rải rác ở nhiều định dạng: clip chuẩn (`parquet`, `json`), tag (`jsonl`), nhãn CoC (`yaml`), 3 lượt kiểm tra (`jsonl/json`), mẫu C (`npz` + `json`), `review.yaml`. Muốn hiểu một keyframe phải mở 5–6 file và tự ghép.
- Duyệt nhãn VLM cần **nhìn chuỗi ảnh**: lỗi của clip 28/02 (xe chạy song song trên đường cong bị đọc thành cut-in) chỉ thấy được khi xem ảnh kèm khoảng cách ngang của tracker, đọc câu chữ và điểm thì không thấy (2026-11-19).
- Quy trình hiện chỉ có dạng chữ (note vault, canvas Obsidian `Alpamayo.canvas` vẽ tay). User muốn thấy **luồng dữ liệu thật** đi qua từng bước và tag được gắn thế nào, giống giao diện LangGraph Studio nhưng trên data VF.

## Goals & Objectives

**Primary goals**

1. **Trang chính: sơ đồ pipeline** (React Flow).
   - Cấu trúc sơ đồ **sinh từ code** của tagdrive (một bản mô tả các bước và dữ liệu vào/ra), không vẽ tay, **không sửa trên web**: sơ đồ phản ánh pipeline thật, đổi pipeline thì đổi code.
   - Hai loại node, theo đúng cách user vẽ canvas Obsidian `Alpamayo.canvas` (nhóm B): **node dữ liệu** (xanh: Dữ liệu ban đầu, A. Clip chuẩn, B. Mẫu data lái, C. Mẫu CoC) và **node quy trình** (đỏ: Chuẩn hoá dữ liệu, Quy trình A → B, A → C, B → C). Trên Obsidian cạnh không gắn được note nên user đặt note quy trình đè lên cạnh; trên web quy trình là node thật, nằm giữa hai node dữ liệu.
   - Node quy trình mở được thành **danh sách bước** bên trong, đánh số giống note vault, mỗi bước có kết quả trên clip đang chọn; vd `Quy trình A → C`: 0 chọn clip → 1 meta-action → 2 chọn keyframe → 3 cắt cửa sổ 8 s → 4 gọi VLM → 5 kiểm tra nhãn → 6 người duyệt.
   - Node chưa làm (D. Mẫu hỏi đáp VQA, E. Chia train/test) hiện mờ, ghi "chưa làm". Nhóm A (các giai đoạn train của Alpamayo) không có data VF, không đưa vào bản này.
   - Mỗi node có nút mở **note vault tương ứng** (chỉ đọc, hiển thị Markdown): node `A. Clip chuẩn` → `04 - Notes/Dataset/A. Clip chuẩn.md`, node `Quy trình A → C` → `Quy trình A -> C.md`... Bảng ánh xạ node → note nằm trong code cùng bản mô tả pipeline.
   - Chọn clip (và lần chạy `data/coc/<run>`): mỗi node hiện số liệu thật (vd "4 keyframe dùng được, 4 bị loại", "6 nhãn, $1.10", "2 sai, 4 chưa duyệt") và trạng thái (đã chạy / chưa chạy / có lỗi).
2. **Bảng chi tiết khi bấm node**: đầu vào và đầu ra của bước đó cho clip / keyframe đang chọn.
   - Clip chuẩn: trình phát ảnh **`CAM_P_F`** theo thời gian thật (JPG gốc, không có mp4), dải thời gian bên dưới: tốc độ ego, đoạn meta-action, tag cut-in, khoảng lỗi `quality.json`, mốc keyframe. Lưới 8 camera để sau (prototype chỉ camera trước).
   - Tracker: vẽ **box** của `outputs/cut_in/<clip>/tracks.csv` lên ảnh (id, loại xe), và **đồ thị khoảng cách ngang** (`y_lat`, m) của từng xe theo thời gian kèm biên làn ego. Dùng để thấy ngay ca xe chạy song song (28/02: `y_lat` giữ −2.0 … −2.3 m).
   - Chọn keyframe: keyframe trên dải thời gian, kể cả keyframe bị loại và lý do, nguồn (meta-action / cut-in, mốc gốc nếu bị dời).
   - Mẫu B: 4 ảnh tại t0, quỹ đạo quá khứ/tương lai (nhìn từ trên xuống).
   - VLM gán CoC: 16 ảnh VLM đã thấy, text meta-action và tốc độ đã gửi, câu CoC, model, effort, token, chi phí, thời gian.
   - 3 lượt kiểm tra: điểm và lời giải thích từng lượt, ảnh của từng lượt.
   - Mẫu C: câu CoC, quỹ đạo, đồ thị gia tốc và độ cong (`action`), `human_review`.
   - Review: form `ok / wrong / unsure`, ghi chú, câu sửa; lưu vào `<run>/review.yaml` qua backend.
3. **Trang kết quả** của một lần chạy: chi phí, phân bố điểm kiểm tra, số nhãn theo kết quả duyệt, danh sách keyframe mà VLM nói có cut-in nhưng tagger không có tag (và ngược lại).
4. **Chỉ chạy bước không tốn tiền từ giao diện**: dựng lại mẫu C offline (sau khi duyệt), dry-run (danh sách keyframe + ước tính chi phí). Bước gọi OpenAI vẫn chạy bằng CLI.

**Non-goals**

- Sửa sơ đồ trên web (kéo, thêm, xoá node / cạnh, ghi chú): sơ đồ sinh từ code.
- Đọc hay ghi file `.canvas` trong vault. `Alpamayo.canvas` giữ nguyên làm tài liệu trong Obsidian.
- Gọi OpenAI từ giao diện (bản này). Nếu thêm sau: phải hiện chi phí ước tính và hỏi xác nhận.
- Nhiều người dùng, đăng nhập, triển khai lên server.
- Lưới 8 camera (để bản sau; prototype chỉ `CAM_P_F`).
- Nhóm A của canvas (giai đoạn train Alpamayo): chưa có data.
- Chạy YOLO / `CutInTagger` từ giao diện (cần GPU, có CLI).
- Đăng ký / nhập clip theo đường dẫn, hàng đợi việc (CPU, GPU, OpenAI có duyệt chi phí), chỉ mục SQLite: **tách thành feature sau** (user chốt 2026-11-19). Mockup tab "Nhập clip" thuộc feature đó.

## User Stories & Use Cases

- Là intern, tôi mở web, chọn clip 03/03, thấy sơ đồ pipeline với số liệu từng bước, bấm "Chọn keyframe" để thấy vì sao keyframe cut-in bị dời từ 0.90 s về 2.00 s.
- Là người duyệt, tôi bấm "VLM gán CoC" ở keyframe 2.20 s của clip 28/02, xem 16 ảnh và câu CoC, chuyển sang "Review" đánh `wrong` kèm ghi chú; bấm "Dựng lại mẫu C" để `human_review` vào mẫu C, không tốn tiền.
- Là mentor / bên train, tôi xem trang kết quả để biết bao nhiêu nhãn đã duyệt, bao nhiêu sai, chi phí bao nhiêu.
- Edge cases: clip chưa có lần chạy CoC nào; keyframe chưa có nhãn hoặc lượt kiểm tra lỗi; `review.yaml` chưa có; file nhãn bị sửa tay sai khuôn; clip thô bị dời (ảnh không đọc được).

## Success Criteria

- [x] Sơ đồ hiện đúng các bước của pipeline, sinh từ code; đổi bản mô tả trong code thì sơ đồ đổi theo.
- [x] Với 2 clip hiện có (`data/coc/terra-medium`), mọi node hiện số liệu khớp file đầu ra.
- [x] Mở được bảng chi tiết của mọi node cho mọi keyframe; 16 ảnh hiện đúng các file trong YAML nhãn.
- [x] Đánh giá trên web ghi đúng vào `review.yaml` (cùng định dạng `tagdrive.coc.review`), dựng lại mẫu C offline thấy `human_review` mới.
- [ ] Trình phát ảnh chạy mượt ở 1× trên laptop (RTX 2050) cho `CAM_P_F`. (Đã chạy được trên PC; chưa đo trên laptop.)
- [x] Chỉ nghe ở `127.0.0.1`; không lộ API key; không gọi OpenAI.

## Constraints & Assumptions

**Constraints**

- Chạy trên máy cá nhân, mạng ngoài; data đọc từ `VF/data/` (Syncthing), không chép vào repo.
- Backend Python dùng lại code `tagdrive` (`PreparedClip`, `tagdrive.coc.*`). Ghi duy nhất vào `<run>/review.yaml` và các file mẫu C khi dựng lại offline.
- Lưu phiên ở trình duyệt của từng máy (URL + localStorage): mở lại tiếp chỗ cũ, giữ ghi chú gõ dở. Không đồng bộ giữa laptop và PC, không có file phiên ở backend (user chốt 2026-11-19).
- Conda env `tagdrive` cho backend; Node 26 / npm 12 có sẵn trên laptop.
- Làm sẵn chỗ để mở rộng cho feature hàng đợi, không làm hàng đợi: API danh sách có phân trang (`limit`, `offset`); đọc dữ liệu qua một lớp `Catalog` (bản này quét thư mục, sau thay bằng SQLite mà không đổi API); dựng lại mẫu C chạy dạng việc nền có `job_id`.

**Quyết định của user (2026-11-19)**

- Bản nháp HTML (`outputs/ui_mockup/`) chỉ để chốt hướng, còn nhiều lỗi; **làm thật rồi sửa dần**, không sửa tiếp bản nháp.

- Làm thành web local, frontend **React + Vite (TypeScript)**, sơ đồ bằng **React Flow**. User quen React và Node; chưa có repo khởi đầu, dựng mới.
- Sơ đồ là trực quan hoá luồng dữ liệu và tag, không phải công cụ sửa pipeline.
- Chỉ chạy bước không tốn tiền từ giao diện.

**Giả định**

- A1. Backend: FastAPI (chưa có trong env, thêm extra `ui`).
- A2. Frontend đặt trong `tagdrive/web/`, build ra file tĩnh cho FastAPI phục vụ; khi phát triển dùng Vite dev server.
- A3. Trình phát ảnh: lật JPG gốc theo `t_us` (có thể thu nhỏ ở backend cho mượt); không mã hoá video.

## Questions & Open Items

- [x] Trình phát clip: prototype chỉ `CAM_P_F`; lưới 8 camera để sau (user, 2026-11-19).
- [x] Vẽ box tracker và đồ thị khoảng cách ngang: có (user, 2026-11-19).
- [x] Node dữ liệu / node quy trình như canvas, nút mở note vault (chỉ đọc), sơ đồ con cho node quy trình: user đồng ý (2026-11-19).
- [x] Thư viện đồ thị dải thời gian: uPlot (design).
- [x] Lưu phiên: trình duyệt của từng máy, không đồng bộ (user, 2026-11-19).
- [x] Hàng đợi + đăng ký clip: feature sau (user, 2026-11-19).
