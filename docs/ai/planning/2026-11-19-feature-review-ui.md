---
phase: planning
title: Project Planning & Task Breakdown
description: Thứ tự task cho web local trực quan hoá pipeline tagdrive và duyệt nhãn VLM
---

# Project Planning & Task Breakdown

## Trạng thái

- 2026-11-20 (chiều): làm lại trang chính theo góp ý user (trực quan hoá dữ liệu, không phải note): bỏ ô "Lần chạy" (tự lấy lần chạy mới nhất có clip); sơ đồ gọn 2 hàng ở trên, vùng chi tiết ở giữa, dải thời gian chung ở đáy; mỗi bước có thẻ Vào → Làm gì → Ra → Dùng cho (đặc tả trong `graph.py`, test kiểm `feeds`). Backend thêm `raw.py` (thời gian cảm biến, NAV, LiDAR, thời gian frame 8 camera), 302 test. Đã có hình: Dữ liệu ban đầu (8 camera, LiDAR, cảm biến, NAV), A. Clip chuẩn, Chuẩn hoá bước 1–5, A → C bước 0–2. Phát hiện trên data thật: CSV ghi −6…54 s còn camera 0–12 s; `Timestamp` của NAV / IMU rung ~10 ms nên tần số phải tính trung bình (trung vị ra 67 Hz thay vì 100 Hz).
- 2026-11-20: Phase 3 xong (chờ user dùng thử). `web/`: Vite 8 + React 19 + React Flow 12 + TS 5.9, không dùng react-router (URL tự quản trong `session.ts`). Chạy: `python scripts/serve_ui.py` (bản build trong `web/dist`) hoặc `npm run dev` trong `web/` (cổng 5173, proxy `/api`). Sửa khi chạy thật: note Obsidian cho danh sách bắt đầu ngay dưới dòng chữ (CommonMark cần dòng trống, nhất là danh sách từ `0.`); phiên cuối chỉ được lưu khi bấm trong app, mở link không lưu → giờ lưu mọi lần đổi.
- 2026-11-19 (khuya): Phase 2 xong, 294 test qua. Làm 2.2 trước 2.1 (stats dùng hàm đọc của data). Chạy thật `scripts/serve_ui.py`: mọi route của 2 clip trả 200 trong < 0.1 s; ảnh 640 px ~70 KB. Phát hiện khi chạy thật: `tracks.csv` có ô NaN (xe không chiếu được xuống mặt đường) → trả `null`; lỗi nội bộ không còn bị trả 400 (chỉ `BadRequest` → 400, file hỏng → 409). Số liệu node khớp: 28/02 $0.315, 2/2 câu sai; 03/03 $0.781, 0/4 đã duyệt; tổng $1.096.
- 2026-11-19 (tối): Phase 1 xong (config, bản mô tả pipeline, `Catalog`), 254 test qua; cài `fastapi 0.165`, `uvicorn 0.54` vào env `tagdrive`. Chạy `Catalog` trên data thật: 2 clip (11.94 s, 19.97 s), run `terra-medium` $1.096 / 28 lượt gọi / 0 lỗi.
- 2026-11-19: requirements, design xong; user chốt: lưu phiên ở trình duyệt từng máy, hàng đợi + đăng ký clip tách feature sau, bản nháp HTML chỉ để chốt hướng, **làm thật rồi sửa dần**.

## Milestones

- [x] M1: Backend đọc được mọi thứ của 2 clip qua API, có test (Phase 1–2)
- [x] M2: Trang sơ đồ chạy với data thật (Phase 3). **Điểm dừng**: user dùng thử, góp ý (2026-11-20: góp ý → làm lại trang chính, task 4.0)
- [x] M3: Hình cho mọi bước A → C, có trình phát và form duyệt (task 4.a). **Điểm dừng**: user duyệt 4 nhãn 03/03 chưa duyệt bằng web (2026-11-20: xong, cả 4 nhãn 03/03 được duyệt là đúng; sửa thêm: đổi keyframe / bước không làm trang nhảy)
- [x] M4: Hình cho A → B, B → C, mẫu B / C; dựng lại mẫu C từ web; trang kết quả; docs (task 4.b, 4.c, 5.2, 5.3).

## Task Breakdown

Backend làm theo TDD trên nhánh `feature-review-ui`; test dùng clip tổng hợp (`tests/helpers.py`) và run giả, không gọi mạng. Frontend: kiểm bằng chạy thật trên 2 clip. Không tự commit: hết mỗi task để working tree cho user đọc.

### Phase 1: Nền backend

- [x] **1.1 Extra `ui` + config.** `pyproject.toml` thêm `ui = ["fastapi", "uvicorn"]`; `configs/ui.yaml` (đường dẫn `data/processed`, `data/coc`, `outputs/cut_in`, `vault`, host, cổng); `server/config.py`.
  Kiểm: test đọc config; host khác `127.0.0.1` / `localhost` thì báo lỗi. Phụ thuộc: không.
- [x] **1.2 Bản mô tả pipeline `server/graph.py`.** Node, cạnh, bước, note như bảng ở design.
  Kiểm: id duy nhất; cạnh trỏ tới node có thật; note có thật trong vault; **số bước khớp các dòng `N. ` đầu dòng trong note** (bỏ qua nếu không có vault). Phụ thuộc: không.
- [x] **1.3 `server/catalog.py`.** Liệt kê clip chuẩn, run, nhãn của một (run, clip) có `limit` / `offset`; đường dẫn ngoài thư mục gốc thì từ chối.
  Kiểm: unit test trên thư mục tạm. Phụ thuộc: 1.1.

### Phase 2: Đọc dữ liệu và API

- [x] **2.1 `server/stats.py`.** `NodeStats` cho từng node / bước (thiếu file → `missing`).
  Kiểm: unit test với run giả; chạy trên 2 clip thật khớp số trong `data/coc/terra-medium`. Phụ thuộc: 1.2, 1.3.
- [x] **2.2 `server/data.py`: timeline, tracks, keyframes, chi tiết keyframe, mẫu C, note.**
  Kiểm: unit test mục tương ứng. Phụ thuộc: 1.3.
- [x] **2.3 Ảnh `server/images.py`.** JPG gốc, thu nhỏ `w`, cache LRU.
  Kiểm: kích thước ảnh trả về; idx ngoài khoảng → 404. Phụ thuộc: 1.3.
- [x] **2.4 Duyệt nhãn.** `PUT review` ghi `review.yaml` (giữ mục khác, ghi file tạm rồi đổi tên, `.bak`), đọc lại bằng `tagdrive.coc.review`.
  Kiểm: unit test ghi / ghi đè / file chưa có. Phụ thuộc: 1.3.
- [x] **2.5 `server/jobs.py` + rebuild.** Việc nền một luồng; `POST rebuild` → `job_id`; `GET /api/jobs/{id}`.
  Kiểm: test với run giả: việc chạy xong, mẫu C có `human_review` mới; lỗi được ghi vào `error`. Phụ thuộc: 2.4.
- [x] **2.6 `server/app.py` + `scripts/serve_ui.py`.** Route như bảng API, phục vụ `web/dist`.
  Kiểm: test bằng `TestClient` cho từng route; chạy thật trên 2 clip. Phụ thuộc: 2.1–2.5.

### Phase 3: Frontend nền + trang sơ đồ

- [x] **3.1 Dựng `web/`** (Vite + React + TS, `@xyflow/react`; không dùng `react-router`), proxy `/api`, `api.ts`.
- [x] **3.2 Trang sơ đồ** (bản đầu, đã thay bằng 4.0): node dữ liệu / quy trình / chưa làm, chọn clip + run, bảng bên phải (mô tả, lấy từ / tạo ra, các bước + kết quả, khung giải thích), mở note (Markdown).
- [x] **3.3 Lưu phiên**: URL + localStorage, thanh "Phiên trước dừng ở ...".
  Kiểm Phase 3: chạy trên 2 clip, số liệu khớp 2.1. **User dùng thử.**

### Phase 4: Hình cho các bước còn lại (gộp vào trang pipeline, thay các tab riêng)

- [x] **4.0 Bố cục mới + hình: dữ liệu thô, clip chuẩn, Chuẩn hoá 1–5, A → C 0–2.**
- [x] **4.a A → C 3–6 + trình phát**: nút phát / dừng cho con trỏ (1×, tải trước ảnh); chọn keyframe; 16 ảnh VLM thấy + text đã gửi; câu CoC + token / chi phí; 3 lượt (thanh điểm, ảnh của từng lượt); form duyệt (phím 1/2/3, nháp tự lưu) → `PUT review`.
  Xong code 2026-11-20 (thử lưu trên bản sao `data/coc`, `review.yaml` thật không đổi). Kèm: thẻ xem nhanh cho mục Vào / Ra, thẻ "Cách làm" cho Chuẩn hoá 1–5 và A → C 0–6, biểu đồ dải tách hàng. **Điểm dừng M3: user duyệt 4 nhãn 03/03 bằng web.**
- [x] **4.b A → B 1–8 và B. Mẫu data lái**: t0 hợp lệ trên dải thời gian; quỹ đạo 16 + 64 mốc nhìn từ trên; 8 × 4 ảnh.
  Xong 2026-11-20: `GET /api/clips/{clip}/t0s` (mọi t0 + lý do loại, `InvalidSample.kind`), `sample_b` thêm mốc thời gian, dòng egomotion quanh t0, thời điểm ảnh thật, các khoá + kích thước; hình riêng cho từng bước (dải t0, mốc thời gian, phóng to nội suy, ENU → hệ xe, 8 × 4 ảnh có độ lệch, bảng khoá); t0 = con trỏ làm tròn 0.1 s.
- [x] **4.c B → C 1–3 và C**: bảng nhãn + điểm; quỹ đạo, gia tốc, độ cong; `human_review`; nút dựng lại (việc nền, API đã có). Thay task 5.1.
  Xong code: `GET /api/runs/{run}/labels` (nhãn + điểm 3 lượt + kết quả duyệt + mẫu C có khớp `review.yaml` không), `GET /api/runs/{run}/{clip}/samples/{t_us}` (phần JSON + quỹ đạo + action + kích thước các mảng của mẫu C); bước 1 bảng nhãn, bước 2 mẫu B tại keyframe (quỹ đạo, 8 × 4 ảnh), bước 3 và node C: lý do + `human_review`, quỹ đạo, gia tốc, độ cong theo trục thời gian clip, bảng mảng `.npz`; thanh "Dựng lại mẫu C" (đỏ khi có mẫu lệch `review.yaml`, theo dõi việc nền tới khi xong rồi tải lại). Lần dựng offline thêm dòng `offline: true` vào `run.yaml`; "Cách làm" của bước VLM bỏ qua dòng này. Thử dựng lại trên bản sao `data/coc`: 4 mẫu 03/03 chuyển "khớp", chỉ `human_review` trong `.json` đổi, `.npz` giữ nguyên; dữ liệu thật không đổi. **Việc của user: bấm "Dựng lại mẫu C" trên dữ liệu thật** để 4 mẫu 03/03 mang kết quả duyệt.

(Kế hoạch cũ của Phase 4, đã thay bằng 4.0 / 4.a: các tab riêng gộp vào trang pipeline; dải thời gian vẽ bằng SVG thay uPlot.)

### Phase 4 cũ: Màn Clip + tracker, Nhãn VLM + duyệt (đã thay)

- [-] **4.1 Trình phát `CAM_P_F`** + box tracker + dải thời gian + đồ thị khoảng cách ngang (uPlot), cùng một con trỏ thời gian.
- [-] **4.2 Màn Nhãn VLM**: 16 ảnh, câu CoC, prompt text, token / chi phí, 3 lượt kiểm tra (làm mờ ảnh không xem), cảnh báo lệch VLM / tagger.
- [-] **4.3 Form duyệt** (phím 1/2/3, nháp tự lưu) → `PUT review`.
  Kiểm Phase 4: user duyệt 4 nhãn 03/03 bằng web; `review.yaml` đúng định dạng.

### Phase 5: Mẫu C, kết quả

- [-] **5.1 Màn Mẫu C** (gộp vào 4.c): quỹ đạo nhìn từ trên, gia tốc, độ cong, `human_review`; nút dựng lại (việc nền).
- [x] **5.2 Trang kết quả**: `GET /api/runs/{run}/summary` (chi phí theo clip và bước từ `usage.jsonl`, mọi nhãn từ `labels`, đếm kết quả duyệt, lệch VLM / tagger trong cửa sổ 2 s trước, 6 s sau keyframe; câu CoC "nói cut-in" = khớp `cut(s|ting)[- ]in`). Trang: thanh kết quả duyệt theo clip, thanh chi phí theo bước + bảng số, dải điểm thấp nhất mỗi lượt tô màu theo kết quả duyệt (bấm chấm mở keyframe ở bước Người duyệt), thẻ lệch VLM / tracker có ảnh `CAM_P_F`, bảng mọi nhãn.
  Trên terra-medium: $1.0955 (khớp `run.yaml`); 2 thẻ lệch là 2 nhãn 28/02 đã duyệt Sai; 2 nhãn sai có điểm 0.85–0.92, không thấp hơn nhãn đúng.
- [x] **5.3 Docs**: implementation, testing, README (cách chạy). Gỡ uPlot (không còn dùng), sửa dòng quyết định trong design doc.

## Dependencies

- `fastapi`, `uvicorn` cài vào conda env `tagdrive` (extra `ui`); npm packages cho `web/`.
- PR #2 (`feature-vf-coc-pipeline`) chưa merge vào `dev`; nhánh này tách từ `fda923d` nên đã có code `tagdrive.coc`.

## Risks & Mitigation

- Note vault đổi số bước → test 1.2 báo, sửa bản mô tả cho khớp.
- Trình phát giật trên laptop → thu nhỏ ảnh `w=960`, tải trước; nếu vẫn giật thì giảm `w`.
- `run_clip(client=None)` ghi đè mẫu C đang mở → rebuild chỉ chạy một việc một lúc, frontend tải lại sau khi xong.
