---
phase: implementation
title: Implementation Guide
description: Ghi chép triển khai giao diện web xem dữ liệu từng bước của pipeline, duyệt nhãn VLM, dựng lại mẫu C và trang kết quả
---

# Implementation Guide

## Development Setup

- Backend: conda env `tagdrive`, `pip install -e ".[ui,prep,coc]"`. Extra `ui` = `fastapi`, `uvicorn`, `httpx` (cho `TestClient`). `coc` cần cho nút dựng lại mẫu C (`traj_to_action` của `alpamayo2_super`, `pip install -e ../alpamayo2`).
- Frontend: Node 26 / npm 12. `cd web && npm ci && npm run build` ra `web/dist/`; backend phục vụ thư mục này. Thư viện: React 19, `@xyflow/react` 12 (sơ đồ), `react-markdown` + `remark-gfm` (note vault). Biểu đồ vẽ bằng SVG tự viết (đã gỡ uPlot).
- Chạy: `python scripts/serve_ui.py` (cổng 8000, đường dẫn trong `configs/ui.yaml`). Khi sửa frontend: `npm run dev` trong `web/` (Vite 127.0.0.1:5173, `/api` chuyển sang 8000). Sửa Python thì khởi động lại backend; sửa frontend mà xem qua 8000 thì `npm run build` lại.
- `web/node_modules/` nằm trong `.gitignore`. Syncthing vẫn đồng bộ thư mục này nếu `.stignore-shared` không bỏ qua (chưa quyết).

## Code Structure

```
src/tagdrive/server/
  config.py    UiConfig (configs/ui.yaml): data/processed, data/coc, outputs/cut_in, vault, host, port
  app.py       FastAPI: các route, chặn Host lạ + ghi khác nguồn, phục vụ web/dist
  catalog.py   Catalog: clip, run, keyframe có phân trang (quét thư mục; feature hàng đợi thay bằng SQLite)
  graph.py     bản mô tả pipeline: Node, Step, Io (mục Vào / Ra + ref xem nhanh), How (cách làm), Param
  how.py       điền giá trị Param từ file thật: meta.json, run.yaml tracker, configs/coc.yaml, run.yaml VLM
  stats.py     số liệu trên node / bước cho (clip, run); badge, callout
  data.py      timeline, tracks, chi tiết một keyframe, note vault
  fields.py    thuộc tính tại thời điểm t: một dòng của mọi file (chuẩn và thô), có đơn vị + nghĩa
  raw.py       clip thô: thời gian cảm biến, đường NAV, LiDAR
  samples.py   A → B: mọi t0 + lý do loại, khoảng egomotion / camera; mẫu B tại t0 không đọc ảnh
  results.py   nhãn của run, mẫu C trên đĩa, trang kết quả, chỗ lệch VLM / tracker
  review.py    ghi một kết quả duyệt vào review.yaml
  jobs.py      việc nền 1 luồng (dựng lại mẫu C)
  images.py    JPG gốc hoặc bản thu nhỏ (cache LRU 600 ảnh)
scripts/serve_ui.py, configs/ui.yaml
web/src/
  App.tsx, session.ts          thanh trên, 2 tab (Pipeline, Kết quả), phiên trong URL + localStorage
  api.ts                       hàm gọi API + kiểu TypeScript
  graph/GraphView.tsx          sơ đồ (node dữ liệu / quy trình / chưa làm, badge)
  pages/PipelinePage.tsx       sơ đồ + chi tiết node / bước + dải thời gian chung + trình phát
  pages/ResultsPage.tsx        trang kết quả của một run
  pipeline/Detail.tsx          thẻ bước: Vào → Làm gì → Ra → Dùng cho; chip bước; giữ vị trí cuộn
  pipeline/Visuals.tsx         hình của từng node / bước (NodeVisual, StepVisual), Fig, Ctx
  pipeline/Preview.tsx         thẻ xem nhanh của mục Vào / Ra; thẻ "Cách làm"
  pipeline/Popover.tsx         thẻ nổi (Esc, bấm ngoài, ×)
  views/                       Cameras, LidarView, Plots (SeriesPlot, PathPlot, ...), Timeline, Tables,
                               FieldsView, Label (16 ảnh, prompt, điểm, form duyệt), SampleB, SampleC
  NoteDrawer.tsx               note vault dạng Markdown
tests/test_server_*.py (14 file), tests/conftest.py (fixture ui_ws)
```

## API

Như mục API Design của design doc. Thêm trong lúc làm: `GET /api/clips/{clip}/fields?t=`, `/raw/sensors`, `/raw/nav`, `/raw/lidar?t=`, `/cameras`, `/t0s`, `GET /api/runs/{run}/labels?clip=`, `GET /api/runs/{run}/{clip}/samples/{t_us}`, `GET /api/runs/{run}/summary`.

## Implementation Notes

### Một nguồn mô tả pipeline (`graph.py`)

- Node, bước, mục Vào / Ra, cách làm đều viết ở `graph.py`; giao diện chỉ vẽ lại. Bước đánh số theo dòng `N. ` của note vault, test đối chiếu.
- Mục Vào / Ra là `Io(text, ref)`; `ref` là khoá của `PREVIEWS` (thẻ xem nhanh), test kiểm mọi ref đều có hình.
- `How(steps, params, code)`: tham số ghi nguồn (`prep.*`, `cut_in.*`, `coc.*`, `run.*`, `=hằng`); `how.py` điền giá trị thật của clip / run đang chọn. `run.*` lấy dòng cuối không `offline` của `run.yaml`: lần dựng lại offline ghi thêm dòng `offline: true` nên không được che cấu hình của lần gọi VLM.

### Trục thời gian

- Mọi thời gian trên giao diện là giây trên trục clip, 0 = frame camera sớm nhất. Tag và `tracks.csv` của tracker tính từ frame `CAM_P_F` đầu: cộng `front0` khi đọc.
- Egomotion (từ NAV, file 60 s) rộng hơn khoảng camera: bắt đầu sớm hơn 6.0 s (28/02) / 7.5 s (03/03). Vì vậy t0 gần 0 vẫn có đủ 1.5 s quỹ đạo quá khứ; chỉ 4 ảnh phải nằm trong khoảng camera. Dải t0 (A → B bước 1–2) vẽ cả hai khoảng (`ego_span_s`, `camera_span_s` của `/t0s`) để thấy điều này.
- Dải trong biểu đồ bị cắt ở mép trục; rê chuột vẫn hiện khoảng thật.

### Máy cảnh báo, người kết luận

- Máy không nói nhãn đúng / sai. Badge, chip và callout chia hai loại (`badge_kind`):
  - `warn` (vàng): cần người xem: nhãn chưa duyệt hoặc "chưa chắc", câu CoC và tracker nói khác nhau về cut-in mà chưa duyệt.
  - `info` (xám): ghi lại kết quả người duyệt, luôn ghi "người duyệt ...".
- Đỏ chỉ dành cho lỗi thật (gọi API lỗi, thiếu calibration, lượt kiểm tra lỗi).
- Callout có `callout_step`: chỉ hiện ở bước nó nói tới (A → C bước 6), không hiện trên mọi bước của quy trình.

### Chỗ lệch VLM / tracker (`results.disagreements`)

- Câu CoC "nói cut-in" khi khớp `cut(s|ting)[- ]in` (không khớp "cut the corner", "shortcut in").
- `vlm_only`: câu nói cut-in mà không tag cut-in nào chạm cửa sổ 2 s trước, 6 s sau keyframe. `tagger_only`: tag cut-in mà không câu nào trong các cửa sổ chạm nó nói cut-in.
- `settled`: `vlm_only` đã có kết quả Đúng / Sai thì coi là đã xử lý (trang kết quả xếp xuống nhóm "Đã duyệt", bước 6 không cảnh báo).

### Duyệt và mẫu C

- `PUT review`: ghi file tạm rồi đổi tên, chép bản cũ sang `review.yaml.bak`; các mục khác giữ nguyên. Nháp form giữ trong localStorage theo (run, clip, keyframe).
- Kết quả duyệt chỉ vào mẫu C lúc dựng mẫu. `labels` so `human_review` trong `.json` với `review.yaml` (`stale`), `needs_rebuild` đếm số mẫu lệch; thanh "Dựng lại mẫu C" đỏ khi có.
- Dựng lại = việc nền `run_clip(..., client=None)` cho mọi clip của run: không gọi API, ghi đè `samples/<t>.npz + .json`, thêm dòng `offline` vào `run.yaml`. Thử trên bản sao `data/coc`: chỉ `human_review` (và `label.yaml_path` khi thư mục khác) đổi trong `.json`; `.npz` giữ nguyên từng byte.

### Bố cục và trạng thái giao diện

- Hình trong một hàng: `Fig` có `ar` (rộng / cao) làm `flex-grow`, nên các hình cùng hàng cao bằng nhau; `fill` = bảng cạnh hình, cao bằng hình, cuộn bên trong; `wide` = cả hàng; `Br` ngắt hàng.
- Chuyển keyframe: chi tiết cũ ở lại (mờ, `inert`) tới khi cái mới tải xong; chuyển bước: `useKeepScroll` giữ chiều cao tạm để trang không nhảy.
- Trình phát: `requestAnimationFrame`, cập nhật con trỏ ~30 lần/s, tải trước ảnh `CAM_P_F` 960 px 2 s phía trước; phím cách phát / dừng; tua tay thì dừng.
- Phiên: `clip, run, tab, node, step, kf, t` trong URL (`replaceState` khi kéo con trỏ), bản sao ở localStorage cho thanh "Phiên trước dừng ở ...".

### Kết quả trên dữ liệu thật (`terra-medium`, 2 clip)

- Trang kết quả: 6 nhãn, 28 lần gọi API, $1.0955 (khớp `run.yaml`); người duyệt chấm 4 đúng (03/03), 2 sai (28/02).
- 2 chỗ `vlm_only` đúng là 2 nhãn sai của 28/02 (xe song song trên đường cong lên cầu, tracker 0 tag). Điểm tự chấm của 2 nhãn này 0.78–0.92, không thấp hơn nhãn đúng: lượt 2 (hành vi) chỉ hỏi về hành động của ego, nên không bắt được cut-in bịa.
- t0 hợp lệ: 03/03 193/200, 28/02 89/120 (còn lại: thiếu ảnh / mất frame `CAM_P_B`, ...).

## Error Handling

- Thiếu file thì `status: missing` trên node, không báo lỗi. Lỗi đọc dữ liệu: 409 (`DataError`), không tìm thấy: 404, tham số sai: 400; giao diện hiện lỗi tại chỗ.
- `review.yaml` đọc không được: bảng nhãn vẫn hiện, kết quả duyệt để trống, `review_error` ghi lý do.
- Việc nền lỗi: trạng thái `error` + thông báo, giữ traceback trong bộ nhớ server (không trả về trình duyệt).

## Security Notes

- Chỉ nghe `127.0.0.1`; `TrustedHostMiddleware` chỉ nhận Host loopback; yêu cầu ghi có `Origin` khác loopback bị từ chối 403.
- Không gọi OpenAI, không đọc key. Chỉ ghi `<run>/review.yaml` (+ `.bak`) và mẫu C khi bấm dựng lại.
- Đường dẫn clip / run / note kiểm tra nằm trong thư mục gốc đã cấu hình (chặn `../`).
