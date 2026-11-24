---
phase: design
title: System Design & Architecture
description: Web local (FastAPI + React/Vite/React Flow) trực quan hoá luồng dữ liệu pipeline tagdrive và duyệt nhãn VLM
---

# System Design & Architecture

## Architecture Overview

```mermaid
graph LR
  subgraph Browser
    G[GraphPage<br/>React Flow] --> P[Side panels]
    R[ResultsPage]
  end
  subgraph "FastAPI (127.0.0.1)"
    API[/api/*/] --> M[pipeline manifest<br/>tagdrive.server.graph]
    API --> D[readers<br/>tagdrive.server.data]
    D --> PC[tagdrive.prep.sample<br/>PreparedClip]
    D --> COC[tagdrive.coc<br/>review, pipeline offline]
  end
  P -->|fetch JSON / JPG| API
  G -->|fetch graph| API
  D --> F1[(data/processed/&lt;clip&gt;)]
  D --> F2[(data/coc/&lt;run&gt;)]
  D --> F3[(outputs/cut_in/&lt;clip&gt;)]
  D --> F4[(vault/04 - Notes, chỉ đọc)]
  COC -->|ghi duy nhất| F5[(&lt;run&gt;/review.yaml, samples/)]
```

- **Backend** `tagdrive.server` (Python, FastAPI, conda env `tagdrive`, extra `ui`): đọc file đầu ra bằng code tagdrive có sẵn, trả JSON và ảnh. Không import OpenAI client.
- **Frontend** `tagdrive/web/` (React + Vite + TypeScript): `@xyflow/react` cho sơ đồ, `uplot` cho dải thời gian (nhiều điểm, nhẹ), SVG cho quỹ đạo nhìn từ trên xuống, `<canvas>` vẽ box tracker đè lên ảnh, `react-markdown` + `remark-gfm` cho note vault (wikilink `[[...]]`, callout `> [!...]`, ảnh nhúng `![[...]]` xử lý bằng một bước biến đổi nhỏ tự viết), `react-router` giữ trạng thái trên URL.
- **Chạy**: khi phát triển, `uvicorn` (cổng 8000) + `npm run dev` (Vite, proxy `/api` sang 8000). Khi dùng: `npm run build` ra `web/dist`, FastAPI phục vụ luôn file tĩnh, một lệnh `python scripts/serve_ui.py`.

## Làm lại trang chính (2026-11-20)

Bản đầu của trang sơ đồ (Phase 3) chỉ có chữ: mô tả, danh sách bước kèm con số, nút note. User: mục tiêu là **trực quan hoá dữ liệu**, không phải đưa note. Sửa:

- **Bỏ ô "Lần chạy"** ở thanh trên. Lần chạy = một lần chạy bước VLM tốn tiền (`data/coc/<run>`, một model + effort); hiện chỉ có `terra-medium`. App tự lấy lần chạy mới nhất có clip đang chọn; tên lần chạy, model, effort hiện trong bước "4 Gọi VLM". Thêm lại ô chọn khi có ≥ 2 lần chạy cần so sánh.
- **Bố cục**: sơ đồ gọn ở trên (chọn node / bước) → vùng chi tiết ở giữa → dải thời gian chung ở dưới (tốc độ, meta-action, cut-in, keyframe, đoạn lỗi), một con trỏ thời gian `t` dùng chung cho mọi hình.
- **Node dữ liệu** hiện chính dữ liệu đó:

| Node | Hình |
|---|---|
| Dữ liệu ban đầu | 8 ảnh camera tại `t` xếp theo vị trí quanh xe; LiDAR nhìn từ trên tại `t`; bảng thời gian từng cảm biến (camera 30 Hz, LiDAR 10 Hz, NAV 100 Hz, IMU 400 Hz, VEHICLE_INFO 50 Hz, VEHICLE_STEER 100 Hz) cho thấy CSV dài 60 s còn camera chỉ ~12–20 s; đường đi theo NAV |
| A. Clip chuẩn | ảnh `CAM_P_F` tại `t`, quỹ đạo xe nhìn từ trên, chỗ mất frame |
| B. Mẫu data lái | tại `t0`: 4 ảnh × 8 camera, 16 mốc quá khứ + 64 mốc tương lai nhìn từ trên |
| C. Mẫu CoC | câu CoC, quỹ đạo, gia tốc + độ cong (`action`), `human_review` |

- **Bước của quy trình**: bấm một bước hiện thẻ **Vào → Làm gì → Ra → Dùng cho** (bước nào / node nào dùng kết quả, bấm để nhảy tới) và hình của dữ liệu vào / ra trên clip đang chọn, vd "1 Meta-action": vào là đường tốc độ + hướng xe, ra là các đoạn hành vi tô màu trên đó, dùng cho "2 Chọn keyframe" và "3 Cắt cửa sổ 8 s". Đặc tả vào / ra / dùng cho của từng bước nằm trong `server/graph.py` (`Step.inputs`, `does`, `outputs`, `feeds`, `view`); test kiểm `feeds` trỏ tới bước / node có thật.
- Dải thời gian, đồ thị: SVG tự vẽ thay uPlot (dữ liệu ít: 10–30 Hz, ≤ 20 s).
- API thêm cho dữ liệu thô: `GET /api/clips/{clip}/raw/sensors` (thời gian từng cảm biến), `/raw/nav` (đường đi NAV cả file), `/raw/lidar?t=` (điểm LiDAR gần `t`, hệ toạ độ xe, đã giảm mẫu), `/cameras` (thời gian frame của 8 camera).
- Thuộc tính tại con trỏ: `GET /api/clips/{clip}/fields?t=` trả, cho mỗi file, dòng gần `t` nhất với từng cột (tên, giá trị, đơn vị, nghĩa). File clip chuẩn: `meta.json`, `egomotion.parquet` (thêm 2 cột tính: yaw, tốc độ), chỉ mục ảnh 8 camera, `quality.json`, `calibration.json` (vị trí x, y, z và hướng nhìn của từng cảm biến trên xe, tiêu cự camera; không đổi theo thời gian). File thô: 4 CSV trong `OTHERS/`, file LiDAR gần nhất. Chỉ ghi nghĩa cho cột đã rõ (code, note, tài liệu VF); cột chưa rõ để trống, không đoán.
- Bố cục hình: các hình trong một hàng chia bề rộng theo tỉ lệ khung (rộng / cao) nên cao bằng nhau; bảng đặt cạnh hình cao đúng bằng hình, cuộn bên trong; không còn ô trống cuối hàng.
- Thẻ xem nhanh: mục Vào / Ra có `ref` (graph.py `Io`, danh sách `PREVIEWS`) bấm được, mở thẻ dữ liệu của mục đó tại con trỏ (bảng thuộc tính, ảnh, LiDAR, bảng xe / tag / đoạn / keyframe, prompt, câu CoC, 3 lượt, review.yaml). Thẻ vẫn mở khi kéo dải thời gian.
- Thẻ "Cách làm" (graph.py `How`): các bước con, tham số, code. Giá trị tham số đọc lúc gọi `/api/graph` từ thứ clip / lần chạy đã dùng (server/how.py): `meta.json` của clip (prep), `run.yaml` của tracker (cut-in), `run.yaml` của lần chạy VLM (model, prompt), `configs/coc.yaml` (cửa sổ, gộp keyframe), hoặc hằng số trong code. Không tìm thấy thì ghi là không tìm thấy, không điền mặc định.
- A → C bước 3–6 làm trên một keyframe (`kf` trong URL, mặc định keyframe có nhãn đầu tiên): dải 16 ảnh (chú thích đọc từ chính prompt đã gửi), 8 tin nhắn, câu CoC + token / chi phí, 3 lượt (ảnh của lượt, thanh điểm, lời giải thích), form duyệt (phím 1/2/3, Ctrl+Enter lưu, nháp trong localStorage). `GET /api/runs/{run}/{clip}/keyframes` trả thêm `verdict` của từng keyframe.
- Trình phát: nút Phát / Dừng ở dải thời gian và phím cách; con trỏ chạy theo thời gian thật, ~30 lần mỗi giây; tải trước ảnh CAM_P_F của 2 s tới; dời con trỏ bằng tay thì dừng. Bước Người duyệt có nút "Xem lại 8 s" (keyframe −2 s tới +6 s).
- Dải thời gian chung: mỗi dòng là đầu ra của một bước (tốc độ: Chuẩn hoá 4; hành vi dọc / ngang: A → C 1; cut-in: A → C 0; mất frame: Chuẩn hoá 5; keyframe: A → C 2). Bấm tên dòng mở bước đó.

## Data Models

### Bản mô tả pipeline (`tagdrive/server/graph.py`)

Sơ đồ sinh từ đây, không vẽ tay, không sửa trên web.

```python
@dataclass
class Node:
    id: str                    # "raw", "prep", "clip", "a_to_b", "sample_b", "a_to_c", "sample_c", ...
    kind: str                  # "data" (xanh) | "process" (đỏ) | "todo" (mờ, chưa làm)
    label: str                 # như canvas: "A. Clip chuẩn", "Quy trình A → C"
    note: str | None           # đường dẫn note vault, vd "04 - Notes/Dataset/Quy trình A -> C.md"
    pos: tuple[float, float]   # vị trí cố định, theo bố cục canvas user (nhóm B)
    what: str                  # một câu bằng lời thường: node này là gì / làm gì
    panel: str | None          # màn mở khi bấm "Xem", vd "clip", "vlm", "sample_c"
    steps: list[Step] = []     # node quy trình: các bước, đánh số theo note vault

@dataclass
class Step:
    no: str                    # số thứ tự như note, vd "0".."6"
    name: str                  # "Chọn keyframe"
    what: str                  # một dòng: làm gì
    panel: str | None          # màn mở khi bấm bước
    todo: bool = False         # bước chưa làm (vẽ nét đứt)

@dataclass
class Edge:
    source: str
    target: str
```

Sơ đồ chính (theo nhóm B của `Alpamayo.canvas`):

| Node | Loại | Note vault | Các bước (đánh số theo note) |
|---|---|---|---|
| Dữ liệu ban đầu | data | `Dữ liệu ban đầu.md` | |
| Chuẩn hoá dữ liệu | process | `Chuẩn hóa dữ liệu.md` | 1 lập mốc thời gian → 2 chỉ mục ảnh → 3 calibration → 4 egomotion → 5 kiểm tra chất lượng |
| A. Clip chuẩn | data | `A. Clip chuẩn.md` | |
| Quy trình A → B | process | `Quy trình A -> B.md` | 1 chọn t0 → 2 kiểm tra t0 → 3 tính các mốc → 4 nội suy → 5 đổi toạ độ → 6 lấy ảnh → 7 ghi thời gian ảnh → 8 đóng gói |
| B. Mẫu data lái | data | `B. Mẫu data lái.md` | |
| Quy trình A → C | process | `Quy trình A -> C.md` | 0 chọn clip (tracker cut-in) → 1 meta-action → 2 chọn keyframe → 3 cắt cửa sổ 8 s → 4 gọi VLM → 5 kiểm tra nhãn (3 lượt) → 6 người duyệt |
| Quy trình B → C | process | `Quy trình B -> C.md` | 1 đọc nhãn → 2 mẫu lái tại keyframe → 3 gắn CoC → 4 viết thành hội thoại (todo, bên train làm) |
| C. Mẫu CoC + mẫu lái có giải thích | data | `C. Mẫu CoC + mẫu lái có giải thích.md` | |
| D. Mẫu hỏi đáp (VQA) | todo | | |
| E. Chia train/test | todo | `E. Chia train test.md` | |

### Bảng bên phải khi bấm node

Bản nháp HTML lần 1 chỉ liệt kê số liệu cho node quy trình ("2 keyframe dùng, 4 bị loại", "kiểm tra 6/6 ok", "duyệt: 2 sai"): user thấy khó hiểu vì không nói quy trình làm gì, số liệu thiếu ngữ cảnh, 7 bước bị giấu sau bấm đúp. Sửa (2026-11-19):

- Một câu nói quy trình / dữ liệu này là gì, bằng lời thường.
- Node quy trình: "Lấy từ" / "Tạo ra"; node dữ liệu: "Tạo bởi" / "Dùng cho". Tên node là link, bấm để chuyển sang node đó.
- Node quy trình: danh sách bước đánh số **giống note vault**. Mỗi bước: tên, làm gì (1 dòng), kết quả trên clip đang chọn; bấm bước để mở màn tương ứng. Bước chưa làm vẽ nét đứt.
- Khi các bước cho kết quả trái nhau (kiểm tra tự động đạt hết nhưng người duyệt thấy sai), có 1 khung giải thích ngay dưới danh sách.
- Dải bước ở đầu màn Clip / Nhãn VLM dùng cùng danh sách bước này (cùng số, cùng tên).

### `NodeStats` (theo clip + lần chạy đang chọn)

```json
{"status": "done | missing | error | todo", "lines": ["2 keyframe → 2 câu CoC, $0.311"], "badge": "2 câu sai",
 "steps": {"2": "6 mốc, 2 dùng", "6": {"text": "2/2 sai", "bad": true}}, "callout": "..."}
```

Hàm tính `NodeStats` nằm cạnh bản mô tả (`server/stats.py`), mỗi node một hàm, đọc qua `Catalog`. Thiếu file thì `status = missing`, không lỗi.

Ví dụ: Clip chuẩn "19.97 s, 8 camera, 1 khoảng mất frame"; A → B "193 mẫu hợp lệ"; VLM gán CoC "4 nhãn, $0.63"; Review "0 ok, 0 sai, 4 chưa duyệt".

### Trạng thái giao diện

Lưu phiên ở trình duyệt của từng máy, không đồng bộ giữa laptop và PC (user chốt 2026-11-19). Ba lớp:

- **Đang xem gì** (clip, run, tab, node, keyframe, thời điểm): ghi lên URL `/?clip=<clip_id>&run=<run>&tab=<tab>&node=<id>&kf=<t_us>&t=<giây>` để gửi link và dùng nút Back; đồng thời tự lưu vào localStorage. Mở lại app thì hiện "Phiên trước dừng ở ... [Mở lại]".
- **Đang gõ dở** (ghi chú, câu sửa trong form duyệt chưa bấm lưu): tự lưu nháp vào localStorage theo (clip, run, keyframe), xoá khi đã lưu.
- **Kết quả duyệt**: không thuộc phiên, ghi thẳng `review.yaml` qua API.

Ghi file duy nhất: `review.yaml` và mẫu C (dựng lại offline) qua API. Không có file phiên ở backend.

## API Design

Tất cả `GET` trả JSON trừ ảnh. Clip và run nhận diện bằng tên thư mục; mọi đường dẫn được kiểm tra nằm trong thư mục gốc đã cấu hình (chống `../`).

| Method, path | Trả về |
|---|---|
| `GET /api/clips?limit=&offset=` | `{items, total}`: clip chuẩn trong `data/processed/` (id, độ dài, camera, số frame) |
| `GET /api/runs?limit=&offset=` | `{items, total}`: lần chạy trong `data/coc/` (tên, model, effort, chi phí, các clip có nhãn) |
| `GET /api/graph?clip=&run=` | `{nodes, edges}` (sơ đồ chính, kèm `children` của node quy trình, `NodeStats` đã tính) |
| `GET /api/clips/{clip}/timeline` | Thời gian frame `CAM_P_F`; tốc độ ego 10 Hz; đoạn meta-action (`ego_10hz` + `run_meta_action`); tag cut-in; khoảng lỗi `quality.json`; keyframe (từ `keyframes.json` của run nếu có, không thì tính bằng `select_keyframes`) |
| `GET /api/clips/{clip}/frames/{camera}/{idx}?w=960` | JPG; `w` thu nhỏ ở backend (OpenCV, cache LRU) cho trình phát mượt; không `w` = JPG gốc |
| `GET /api/clips/{clip}/tracks` | `tracks.csv` gọn theo xe (t, frame, box, `x_fwd`, `y_lat`, loại) + `lane.csv`; rỗng nếu chưa chạy tagger |
| `GET /api/clips/{clip}/sample_b?t0_us=` | Mẫu B không ảnh (`with_images=False`): quỹ đạo, chỉ mục ảnh, lý do nếu t0 không hợp lệ |
| `GET /api/runs/{run}/{clip}/keyframes` | Mọi keyframe + tóm tắt: câu CoC, điểm nhỏ nhất, kết quả duyệt |
| `GET /api/runs/{run}/{clip}/keyframes/{t_us}` | Chi tiết: YAML nhãn (text prompt, 16 frame, usage), 3 bản ghi kiểm tra, mẫu C (`json` + `action`, quỹ đạo từ `npz` dạng list), mục `review.yaml` |
| `GET /api/clips/{clip}/t0s` | Mọi t0 ứng viên (mỗi 0.1 s) với `ok` hoặc lý do loại (`InvalidSample.kind`, camera) |
| `GET /api/runs/{run}/labels?clip=` | Mọi nhãn của run (hoặc của một clip): câu CoC, điểm thấp nhất + giải thích của 3 lượt, kết quả duyệt, mẫu C trên đĩa có mang đúng kết quả duyệt không (`stale`), `needs_rebuild` |
| `GET /api/runs/{run}/{clip}/samples/{t_us}` | Một mẫu C: phần JSON (bỏ `image_files`, chỉ đếm), quỹ đạo, `action` 64 × 2, tên + kích thước + kiểu của mọi mảng trong `.npz`, `stale` |
| `GET /api/runs/{run}/summary` | Trang kết quả: thông tin run, chi phí theo clip × bước (`usage.jsonl`), `labels` (như route trên), đếm theo kết quả duyệt, danh sách lệch VLM / tagger (`vlm_only`, `tagger_only`) kèm chỉ số frame `CAM_P_F` để làm ảnh nhỏ |
| `PUT /api/runs/{run}/review/{clip}/{t_us}` | Body `{verdict, note, corrected_coc}`; ghi `review.yaml` (giữ các mục khác, file tạm rồi đổi tên, `.bak`); trả mục đã lưu |
| `POST /api/runs/{run}/rebuild` | Tạo việc nền `run_clip(..., client=None)` cho các clip của run (dựng lại mẫu C offline, không gọi API); trả `{job_id}` |
| `GET /api/jobs/{job_id}` | `{state: queued | running | done | error, progress, result, error}` |
| `GET /api/clips/{clip}/dry-run` | Danh sách keyframe + ước tính chi phí (`run_clip(..., dry_run=True)`) |
| `GET /api/notes?path=` | Nội dung Markdown note vault (chỉ đọc, chỉ trong `vault/`) |
| `GET /api/vault-file?path=` | Ảnh nhúng trong note (`98 - Attachments/`) |

"Lệch VLM / tagger": keyframe có câu CoC chứa "cut" mà clip không có tag `cut_in` phủ cửa sổ 8 s của nó, và ngược lại. Chỉ là gợi ý để người duyệt xem, không tự kết luận.

## Component Breakdown

### Backend (`src/tagdrive/server/`)

| Module | Việc |
|---|---|
| `config.py` | `UiConfig` (`configs/ui.yaml`): đường dẫn `data/processed`, `data/coc`, `outputs/cut_in`, `vault`, host `127.0.0.1`, cổng |
| `graph.py` | Bản mô tả pipeline (node, cạnh, bước, note) |
| `stats.py` | `NodeStats` của từng node / bước cho (clip, run) |
| `catalog.py` | `Catalog`: liệt kê clip, run, nhãn có phân trang; bản này quét thư mục, feature hàng đợi thay bằng SQLite |
| `data.py` | Đọc chi tiết: timeline, tracks, nhãn, bản ghi kiểm tra, mẫu C, note; kiểm tra đường dẫn |
| `jobs.py` | Việc nền một luồng (dựng lại mẫu C), trạng thái trong bộ nhớ |
| `images.py` | Đọc JPG, thu nhỏ, cache |
| `app.py` | FastAPI: các route ở trên, phục vụ `web/dist` |
| `scripts/serve_ui.py` | Chạy `uvicorn` ở `127.0.0.1` |

### Frontend (`web/src/`)

| Phần | Việc |
|---|---|
| `pages/GraphPage.tsx` | Thanh chọn clip + run; React Flow sơ đồ chính; bấm node thì mở bảng bên phải (mục "Bảng bên phải khi bấm node") |
| `graph/` | Node tuỳ biến: `DataNode` (xanh), `ProcessNode` (đỏ), `TodoNode` (mờ), hiện `lines` + `badge` + trạng thái + nút note |
| `panels/ClipPanel.tsx` | `FramePlayer` (`CAM_P_F`, lật JPG theo `t_us`, tải trước, phát / tạm dừng / tua, tốc độ 0.25–2×) + `TrackOverlay` (box trên `<canvas>`) + `Timeline` (uPlot: tốc độ, meta-action, cut-in, lỗi, keyframe; bấm để tua) + `LateralPlot` (uPlot: `y_lat` từng xe + biên làn) |
| `panels/KeyframesPanel.tsx` | Bảng keyframe: nguồn, dời từ đâu, trạng thái / lý do |
| `panels/SampleBPanel.tsx` | 4 ảnh tại t0 + quỹ đạo SVG |
| `panels/CocPanel.tsx` | Lưới 16 ảnh (đánh dấu ảnh t0), text meta-action và tốc độ, câu CoC, model / effort / token / chi phí |
| `panels/ValidationPanel.tsx` | 3 lượt: điểm (thanh), lời giải thích, ảnh của lượt |
| `panels/SampleCPanel.tsx` | Câu CoC, quỹ đạo SVG, đồ thị `action` (gia tốc, độ cong), `human_review` |
| `panels/ReviewPanel.tsx` | Form `ok / wrong / unsure`, ghi chú, câu sửa → `PUT`; nút "Dựng lại mẫu C" → `POST rebuild` |
| `panels/NotePanel.tsx` | Note vault dạng Markdown (wikilink, callout, ảnh nhúng) |
| `pages/ResultsPage.tsx` | Trang kết quả từ `summary` |
| `api.ts` | Hàm gọi API + kiểu dữ liệu TypeScript |

## Design Decisions

| Quyết định | Lý do | Phương án đã loại |
|---|---|---|
| Sơ đồ sinh từ code, vị trí cố định theo canvas user | Phản ánh pipeline thật; user đã quen bố cục canvas | Sửa sơ đồ trên web; đọc `Alpamayo.canvas` (tài liệu, không phải pipeline) |
| Node quy trình là node thật, có sơ đồ con | Trên Obsidian cạnh không gắn note nên user đặt note đè lên cạnh; web không có giới hạn đó | Gắn quy trình vào nhãn cạnh |
| FastAPI dùng lại code tagdrive | Không viết lại logic đọc data; Python sẵn trong env | Node backend đọc thẳng file (phải viết lại đọc parquet, npz, chọn keyframe) |
| SVG tự vẽ cho dải thời gian và đồ thị (đổi từ uPlot khi làm 4.0) | Cần tách dải thành hàng, nhãn chỉ hiện khi vừa, đánh dấu, phóng to; số điểm sau khi rút gọn vẫn nhẹ cho SVG; một kiểu vẽ cho mọi hình | uPlot (khó tuỳ biến hàng dải và nhãn), ECharts (nặng) |
| Thu nhỏ ảnh ở backend cho trình phát | JPG gốc 1920×1536 (~0.5–1 MB) lật 30 Hz trên laptop sẽ giật; panel CoC vẫn xem được ảnh gốc | Mã hoá video (user đã bỏ nén video ở feature trước) |
| Phiên: URL + localStorage của từng máy | Chia sẻ link một keyframe; mở lại tiếp chỗ cũ; không mất ghi chú gõ dở. User không cần đồng bộ 2 máy | File phiên ở backend (Syncthing đồng bộ), đăng nhập + DB (chỉ cần khi nhiều người dùng) |
| Chỉ chạy bước không tốn tiền | User chốt; tránh bấm nhầm tốn tiền | Nút gọi OpenAI |
| `Catalog` + phân trang + việc nền, chưa có hàng đợi | Feature hàng đợi thay phần bên trong, không đổi API và frontend | Làm luôn hàng đợi + SQLite (user tách ra feature sau) |
| Bước của quy trình đánh số theo note, test đối chiếu note | Giao diện và note nói cùng một thứ; đổi note mà quên code thì test báo | Tự đặt tên bước (bản nháp lần 1: khó hiểu) |

## Non-Functional Requirements

- Chỉ nghe `127.0.0.1`; không đăng nhập (một người dùng, máy cá nhân).
- Chặn trang web lạ gọi vào server: `Host` phải là loopback (chống DNS rebinding); `PUT` / `POST` có `Origin` khác loopback bị từ chối (403).
- Mã lỗi: tên / tham số sai → 400 (`BadRequest`); không có → 404 (`NotFound`); file trên đĩa hỏng (vd `review.yaml`) → 409 (`DataError`), không ghi đè; lỗi khác → 500.
- Ảnh trình phát: frontend chọn `w` theo bề rộng khung; JPEG chất lượng 75 (640 px ~70 KB, 960 px ~150 KB).
- Đọc chỉ trong các thư mục gốc cấu hình; ghi chỉ `review.yaml`, mẫu C (offline). Không đọc `.env`, không có API key trong server.
- Trình phát `CAM_P_F` 1× mượt trên laptop (ảnh thu nhỏ theo khung, tải trước ~1 s).
- `GET /api/graph` dưới 1 s với 2 clip (cache theo thời điểm sửa file).
