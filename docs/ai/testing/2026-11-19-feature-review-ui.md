---
phase: testing
title: Testing Strategy
description: Test backend giao diện web (pytest trên workspace tổng hợp) và kiểm giao diện bằng trình duyệt headless trên 2 clip thật
---

# Testing Strategy

## Test Coverage Goals

- Backend `tagdrive.server`: unit + integration test trên một workspace tổng hợp giống `VF/` (fixture `ui_ws` trong `tests/conftest.py`: clip chuẩn 10 s, output tracker, một run CoC với client OpenAI giả, `review.yaml`, vault). Không test nào đọc `VF/data`, gọi mạng hay cần API key.
- Frontend: không có test tự động; `tsc --noEmit` chạy trong `npm run build`. Giao diện kiểm bằng ảnh chụp Chrome headless trên 2 clip thật.
- Mọi phép thử có ghi (`PUT review`, dựng lại mẫu C) chỉ chạy trên bản sao `data/coc` (thư mục tạm của test, hoặc server phụ cổng 8010 trỏ vào bản sao); `review.yaml` thật chỉ do user ghi qua web.

Kết quả 2026-11-20: `pytest -q` 325 passed (86 test trong 14 file `test_server_*.py`).

## Unit Tests

### config, app (bảo mật)

- [x] `configs/ui.yaml` của repo trỏ đúng `VF/data`; đường dẫn tương đối tính từ gốc repo; khoá lạ bị từ chối.
- [x] Host không phải loopback bị từ chối; loopback (`127.0.0.1`, `localhost`, `[::1]`) được nhận.
- [x] Yêu cầu ghi có `Origin` khác nguồn bị 403.
- [x] Tên clip / run / note có `../` hoặc không tồn tại: 400 / 404; note chỉ đọc trong `vault/`.

### catalog, data, raw, fields, images

- [x] Clip / run sắp xếp và phân trang, giới hạn `limit`; keyframe có cờ có nhãn và kết quả duyệt.
- [x] Timeline từ run, và khi chưa có run thì tự tính keyframe; tracks theo trục clip; thiếu output tracker thì rỗng.
- [x] Chi tiết keyframe (có / không nhãn, thời điểm lạ).
- [x] Clip thô: thời gian từng cảm biến, cả đường NAV, LiDAR gần nhất trong hệ xe và giảm điểm, thời gian frame camera.
- [x] Thuộc tính tại t: dòng egomotion, dòng CSV thô, vị trí calibration, giá trị JSON được (không NaN).
- [x] Ảnh: bytes gốc khi không có `w`, thu nhỏ giữ tỉ lệ, không phóng to, camera / chỉ số lạ, `w` sai.

### graph, how, stats

- [x] Id duy nhất, cạnh trỏ đúng node; node quy trình nằm giữa node dữ liệu; mọi node dữ liệu có hình.
- [x] Bước A → C đánh số theo note vault; mọi bước có Vào / Làm gì / Ra, `feeds` trỏ đúng.
- [x] Mọi `ref` xem nhanh có trong `PREVIEWS`; bước có hình thì có "Cách làm"; mục Vào / Ra có text + ref.
- [x] Tham số "Cách làm" lấy từ file thật: `meta.json` của clip, `run.yaml` tracker, `run.yaml` VLM (bỏ qua dòng `offline`).
- [x] Số liệu node: mọi node có stats; phía clip; các bước A → C từ run; chưa có run thì A → C `missing` nhưng vẫn có số của bước 0–2.
- [x] Máy chỉ cảnh báo: nhãn chưa duyệt -> badge `warn` "1 cần người xem", chip bước 6 `warn` (không `bad`); câu nói cut-in mà tracker không có, chưa duyệt -> callout "Máy không biết bên nào đúng".
- [x] Người duyệt chấm sai -> badge `info` "người duyệt: 1 sai", callout chỉ ở bước 6, node C không có badge.

### samples (A → B)

- [x] `/t0s` trùng `PreparedClip.valid_t0s`; t0 không hợp lệ ghi loại lý do (+ camera).
- [x] Mẫu B: mốc thời gian quỹ đạo / ảnh, các khoá + kích thước.
- [x] Khoảng egomotion bao khoảng camera (NAV dài hơn video).

### review, results, jobs

- [x] `review.yaml`: tạo file có header; sửa một mục giữ mục khác + `.bak`; verdict rỗng xoá kết quả; verdict / nhãn lạ bị từ chối; file hỏng không bị ghi đè (409).
- [x] `labels`: câu, điểm thấp nhất từng lượt (khớp số trên chip bước 5), trạng thái mẫu C; kết quả duyệt mới -> `stale`, `needs_rebuild` 1.
- [x] `sample_c`: đọc đúng mẫu đã ghi (action 64 × 2, quỹ đạo 64, các mảng + shape, không trả `image_files`); thời điểm lạ -> 404.
- [x] `summary`: chi phí theo bước cộng lại bằng chi phí run; đếm kết quả duyệt; tracker và câu khớp nhau -> không có chỗ lệch.
- [x] Chỗ lệch: tracker rỗng -> `vlm_only` tại keyframe; tag xa mọi cửa sổ -> thêm `tagger_only`; regex cut-in không khớp "cut the corner", "shortcut in".
- [x] Việc nền: chạy và báo tiến độ, lỗi được ghi, một việc một lúc, job lạ 404.

## Integration Tests

- [x] Qua `TestClient`: danh sách, sơ đồ có stats, các route clip / thô, keyframe + chi tiết, note.
- [x] `PUT review` rồi `POST rebuild` + chờ job: mẫu C có `human_review` mới.
- [x] `review.yaml` hỏng: route trả 409.

## End-to-End Tests (2 clip thật, Chrome headless)

Server chính (8000) trên `VF/data`; script chụp `node shoot.mjs <url> <out.png> [js]` trong scratchpad của phiên.

- [x] Mọi node và bước của Chuẩn hoá, A → B, A → C, B → C, mẫu B, mẫu C có hình, không lỗi, không ô trống.
- [x] Thẻ xem nhanh: mở / đóng (Esc, bấm ngoài, ×), giữ mở khi kéo con trỏ.
- [x] Duyệt (trên bản sao): phím 1/2/3, Ctrl+Enter lưu, sang keyframe sau; `review.yaml` thật không đổi (so sha256).
- [x] Trình phát: bắt đầu 8.625 s, sau 1.5 s ở 10.125 s; dừng; tua tay thì dừng.
- [x] Chuyển keyframe / bước không làm trang nhảy vị trí cuộn.
- [x] Dựng lại mẫu C (server phụ trên bản sao): 4 mẫu 03/03 từ "cần dựng lại" sang "khớp", chỉ `human_review` đổi, `.npz` giữ nguyên; thư mục `data/coc` thật không đổi (sha256 cả cây). Sau đó user tự bấm trên dữ liệu thật.
- [x] Trang kết quả: tổng $1.0955 khớp `run.yaml`; 2 chỗ lệch = 2 nhãn 28/02 user chấm sai; bấm chấm điểm / dòng bảng mở đúng keyframe ở bước Người duyệt.
- [x] A → B bước 2, t = 0.37 s (28/02): thanh quá khứ nằm trong dòng egomotion, 4 ảnh trong dòng camera.
- [ ] Trình phát mượt ở 1× trên laptop (RTX 2050): chưa đo trên laptop, mới thử trên PC.

## Test Data

- Workspace tổng hợp: `make_raw_clip` (10 s video, NAV 18 s) -> `convert_clip`; tracker giả (`tracks.csv`, `lane.csv`, 1 tag cut-in 2.5–6.0 s); `run_clip` với `FakeOpenAI` (câu "Slow down for the car cutting in.", điểm 0.70–1.0).
- Dữ liệu thật: `data/processed` (03/03, 28/02), `data/coc/terra-medium`, `outputs/cut_in`.

## Test Reporting & Coverage

- `pytest -q` toàn bộ (gồm feature trước); `cd web && npm run build` (có `tsc`).
- Kết quả E2E ghi ở planning doc (từng task) và timeline vault.
