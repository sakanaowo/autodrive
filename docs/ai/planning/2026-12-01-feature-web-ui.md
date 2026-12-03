---
phase: planning
title: Kế hoạch code web UI cho mentor
description: Các task theo thứ tự ưu tiên của requirements 2026-12-01-feature-web-ui
---

# Web UI cho mentor: kế hoạch code

> **Cho người thực hiện:** làm theo superpowers:executing-plans (hoặc subagent-driven-development), từng task, đánh dấu `- [ ]` khi xong.

**Goal:** web app local (FastAPI + React) để mentor đưa clip VF thô vào, chạy và xem các bước data của pipeline, duyệt câu CoC, gán nhãn cut-in, xuất mẫu train.

**Architecture:** backend `tagdrive.server` (FastAPI) đọc cây `data/pipeline/<run>/`, chạy **chính entry script** (`scripts/preprocess.py`, `phase1.py`, `phase2.py`) trong tiến trình con, và ghi đúng hai file của người qua hàm thư viện có test. Frontend React + TypeScript (Vite) trong `web/`, build ra `src/tagdrive/server/static/` và **commit bản build**, nên máy mentor chỉ cần Python.

**Tech Stack:** Python 3.12, FastAPI 0.165, uvicorn, starlette 1.10 (`FileResponse` hỗ trợ Range cho video), pytest + `fastapi.testclient`; Node 26 / npm chỉ để build; React 18, TypeScript, Vite; vẽ bằng SVG tự viết (không thư viện biểu đồ, không tải gì từ CDN).

**Spec:** `docs/ai/requirements/2026-12-01-feature-web-ui.md`

## Global Constraints

- Server chỉ nghe `127.0.0.1`; không đăng nhập.
- Data root: `$TAGDRIVE_DATA`, mặc định `VF/data` (`tagdrive.pipeline.run.default_data_root()`); key: `OPENAI_API_KEY` hoặc `tagdrive/.env`. Không ghi cứng đường dẫn.
- Tên máy đọc (module, route, khoá JSON, file) tiếng Anh snake_case; chữ hiện trên giao diện tiếng Việt.
- P2.2, P2.3 chỉ chạy `--api` khi đã có ước tính cho đúng run đó và request mang đúng tổng chi phí của ước tính.
- Web chỉ ghi vào `review.yaml` (P2.4) và `human_labels/<clip>.yaml` (T3e), mỗi lần thay đúng một mục, ghi qua file tạm rồi `os.replace`. Mọi file khác chỉ đọc (trừ cache và trạng thái của web trong `<run>/.web/`, và thư mục xuất mẫu).
- Không có logic xử lý data riêng trong server: chạy bước = chạy entry script.
- Không train, không hiện kết quả train (P1.3–P1.5, P2.6–P2.7 không có trong web).
- Mọi đường dẫn file nhận từ trình duyệt phải resolve vào bên trong thư mục được phép (run, `raw/<clip>`); ngoài ra trả 404.
- Test cũ (279) vẫn qua.

## Review Focus

1. **Clip chưa gán nhãn cut-in mà T3e tính tag của máy thành FP.** Khung nhãn trống hiện bị hiểu là "clip không có cut-in". Người dùng sẽ thấy precision giả. → Task 3.
2. **Hai tab trình duyệt cùng lưu `review.yaml`**: lần lưu sau không được xoá mục của lần trước. → Task 4 (đọc file mới nhất ngay trước khi ghi).
3. **Đường dẫn có `..` hoặc symlink trỏ ra ngoài** ở route đọc file. → Task 5.
4. **Bấm "Gọi API" khi ước tính cũ** (keyframe đã đổi sau khi chạy lại P2.1). → Task 11: ước tính lưu kèm hash của các `keyframes.json`; lệch thì từ chối.
5. **Thêm clip có thư mục thiếu `CAM_P_*`, NAV hoặc calibration**: phải báo thiếu gì trước khi tạo symlink, không để T1 chạy rồi mới lỗi. → Task 11.

---

## Cấu trúc file

```
src/tagdrive/fileio.py                 write_atomic (dùng cho hai file của người)
src/tagdrive/coc/review.py             + save_review_entry
src/tagdrive/evaluate.py               + LABEL_TEMPLATE có `labeled: false`, + save_human_labels, + is_labeled
src/tagdrive/pipeline/preprocess.py    T3e bỏ clip chưa gán nhãn khỏi tổng
src/tagdrive/pipeline/phase1.py        P1.2 chọn mẫu, default_sample
src/tagdrive/pipeline/phase2.py        estimate_json; refresh_review_note
src/tagdrive/server/__init__.py
src/tagdrive/server/app.py             create_app, mount static
src/tagdrive/server/paths.py           safe_join, RunNotFound
src/tagdrive/server/runs.py            route đọc run, bước, file
src/tagdrive/server/media.py           route ảnh frame, timeline
src/tagdrive/server/samples.py         route mẫu phase 1 / 2
src/tagdrive/server/coc.py             route CoC + lưu duyệt
src/tagdrive/server/jobs.py            JobRunner + route tạo run, thêm clip, chạy bước, ước tính
src/tagdrive/server/export.py          route xuất mẫu
src/tagdrive/server/labels.py          route nhãn cut-in
src/tagdrive/server/static/            bản build của web/ (commit)
scripts/serve_web.py
web/                                    package.json, vite.config.ts, src/...
tests/test_fileio.py, test_review_save.py, test_human_labels.py, test_server_*.py
```

Fixture chung cho test server (`tests/server_fixtures.py`): một run `2026-12-01_smoke` dựng như `tests/test_pipeline_phase2.py` (`make_raw_clip` 10 s, T1, T2, tag T3 giả, P2.1, CoC cũ giả qua `old_coc_run`), trả `(data_root, run)`.

---

### Task 1: P1.2 chọn được mẫu

**Files:** Modify `src/tagdrive/pipeline/phase1.py`, `scripts/phase1.py`; Test `tests/test_pipeline_phase1.py`

**Interfaces:**
- Produces: `default_sample(run: Run, records: list[dict]) -> tuple[str, float]`; `p1_2_conversation(run, overwrite=False, sample: tuple[str, float] | None = None, ...)`; CLI `--sample CLIP_ID:T0_S`.

- [ ] Test `test_default_sample_prefers_show_sample_then_keyframe_then_middle`: run có clip `SHOW_SAMPLE[0]` → trả `SHOW_SAMPLE`; run khác có P2.1 với keyframe ok đầu tiên 2.5 s → `(clip, 2.5)`; không có P2.1 → t0 của mẫu ở giữa danh sách của clip đầu tiên.
- [ ] Chạy, thấy FAIL.
- [ ] Viết `default_sample` (clip lấy theo `run.clips[0]` trừ khi có clip khớp tiền tố `SHOW_SAMPLE[0]`); `p1_2_conversation` dùng nó khi `sample is None`; `scripts/phase1.py` thêm `--sample` (tách `clip:t0` ở dấu `:` cuối).
- [ ] Chạy `pytest tests/test_pipeline_phase1.py -q`: PASS.
- [ ] Commit `feat(pipeline): P1.2 sample chosen per run`.

### Task 2: ước tính P2.2 ra JSON

**Files:** Modify `src/tagdrive/pipeline/phase2.py`, `scripts/phase2.py`; Test `tests/test_pipeline_phase2.py`

**Interfaces:**
- Produces: `p2_2_coc_vlm(..., estimate_json: Path | None = None)`; CLI `--estimate-json PATH` (ngụ ý `--estimate`). File: `{"run_id", "keyframes_hash", "rows": [{"clip_id", "t_us", "images", "input_tokens", "output_tokens", "cost_usd"}], "total_usd"}`; `keyframes_hash(run: Run) -> str` (sha256 của các `01_keyframes/<clip>/keyframes.json` theo thứ tự clip).

- [ ] Test `test_estimate_json_lists_every_ok_keyframe`: fixture có 1 keyframe ok → 1 dòng, `total_usd == sum(cost_usd)`, `keyframes_hash == keyframes_hash(run)`; thư mục P2.2 không được tạo.
- [ ] FAIL → viết (dòng lấy nguyên từ `estimate_clip`, thêm `clip_id`) → PASS.
- [ ] Commit `feat(pipeline): P2.2 estimate as JSON`.

### Task 3: T3e không tính clip chưa gán nhãn

**Files:** Modify `src/tagdrive/evaluate.py`, `src/tagdrive/pipeline/preprocess.py`; Test `tests/test_pipeline_preprocess.py`

**Interfaces:**
- Produces: `LABEL_TEMPLATE` thêm dòng `labeled: false` sau `clip_id`; `is_labeled(path) -> bool` (thiếu khoá `labeled` = đã gán, để file cũ vẫn đúng); `results.json` có `"unlabeled": [clip_id, ...]`, mục của clip chưa gán là `{"labeled": false, "preds": n}`.

- [ ] Test `test_t3e_leaves_unlabeled_clips_out`: run 1 clip, T3 có 1 tag, T3e không có nhãn → `results["total"]` có TP 0, FP 0, FN 0; `results["unlabeled"] == [clip]`. Test thứ hai: file nhãn cũ không có khoá `labeled` vẫn được tính.
- [ ] FAIL → viết → PASS (`pytest tests/test_pipeline_preprocess.py tests/test_evaluate*.py -q`).
- [ ] Commit `fix(pipeline): T3e skips clips not labeled yet`.

### Task 4: ghi hai file của người

**Files:** Create `src/tagdrive/fileio.py`; Modify `src/tagdrive/coc/review.py`, `src/tagdrive/evaluate.py`, `src/tagdrive/pipeline/phase2.py`; Test `tests/test_fileio.py`, `tests/test_review_save.py`, `tests/test_human_labels.py`

**Interfaces:**
- Produces:
	- `write_atomic(path: Path, text: str) -> None` (file tạm cùng thư mục + `os.replace`)
	- `save_review_entry(review_path: Path, labels_dir: Path, clip_id: str, t_us: int, verdict: str | None, note: str, corrected_coc: str, reviewer: str | None) -> dict` (trả mục đã lưu; `verdict` ngoài `VERDICTS` → `ValueError`; keyframe không có trong `labels_dir` → `KeyError`)
	- `review_template` giữ thêm `reviewer` riêng của từng mục nếu có
	- `save_human_labels(path: Path, clip_id: str, labels: list[dict]) -> None` (ghi phần chú thích của `LABEL_TEMPLATE`, `labeled: true`, rồi `labels`; kiểm như `load_labels`: đủ khoá, `end_s >= start_s`, `start_s <= enter_s <= end_s` nếu có `enter_s`)
	- `refresh_review_note(run: Run) -> str` (cập nhật `note` của P2.4 trong `run.yaml`, chữ như `p2_4_human_review`: "x/y câu đã duyệt (ok n, wrong n)")

- [ ] Tests:
	- `test_write_atomic_leaves_no_partial_file` (lỗi giữa chừng do `os.replace` bị patch ném lỗi → file cũ còn nguyên, không còn file tạm)
	- `test_save_review_entry_changes_only_that_entry`: review 2 mục; lưu mục 2 → mục 1 giữ nguyên `verdict`, `note`, `corrected_coc`; file bắt đầu bằng `HEADER`; `review_for` đọc lại đúng
	- `test_save_review_entry_reads_latest_file`: ghi tay mục 1 sau khi đã đọc lần trước, rồi lưu mục 2 → mục 1 mới vẫn còn
	- `test_save_review_entry_rejects_bad_verdict`
	- `test_save_human_labels_roundtrip`: 2 đoạn → `load_labels` ra 2 `Tag`, `is_labeled` True, file chứa dòng chú thích `# Definitions`; `end_s < start_s` → `ValueError`, file cũ không đổi
	- `test_refresh_review_note`
- [ ] FAIL → viết → PASS.
- [ ] Commit `feat: atomic writers for review.yaml and cut-in labels`.

### Task 5: backend đọc run

**Files:** Create `src/tagdrive/server/{__init__,app,paths,runs}.py`, `scripts/serve_web.py`, `tests/server_fixtures.py`; Modify `pyproject.toml` (extra `web = ["fastapi", "uvicorn[standard]"]`, thêm `httpx` vào `dev` cho `TestClient`, `package-data` cho `server/static/**`); Test `tests/test_server_runs.py`

**Interfaces:**
- Produces:
	- `create_app(data_root: Path, static_dir: Path | None = None) -> FastAPI`; `app.state.data_root`
	- `safe_join(base: Path, rel: str) -> Path` (resolve, phải nằm trong `base.resolve()`, không thì `HTTPException(404)`)
	- `GET /api/runs` → `[{"run_id", "mode", "clips", "created"}]` mới nhất trước
	- `GET /api/runs/{run_id}` → `{"run_id", "mode", "clips", "steps": [{"id", "block", "block_title", "title", "does", "inputs", "outputs", "cost", "human", "per_clip", "home", "status": {"how": "run"|"reuse"|"skipped"|null, "date", "source", "note"}}]}` theo thứ tự `STEPS`; bước train (`cost == TRAIN`) không có trong danh sách
	- `GET /api/runs/{run_id}/steps/{step_id}/files?clip=` → `[{"path" (tương đối run), "kind": "image"|"video"|"json"|"yaml"|"text"|"other", "size"}]`, ưu tiên file khớp `view`
	- `GET /api/runs/{run_id}/file/{path:path}` → `FileResponse` qua `safe_join(run.path, path)`
	- `scripts/serve_web.py [--data DIR] [--port 8000]`: `uvicorn.run(create_app(...), host="127.0.0.1")`

- [ ] Tests: liệt kê run của fixture; danh sách bước không có `P1.3`; status của `T1` là `run`; files của T1 có `checks/checks.json` kind `json`; `GET .../file/../../raw/x` → 404; `GET .../file/preprocess/01_standard_clip/<clip>/meta.json` → 200; request có header `Range: bytes=0-9` cho một file mp4 nhỏ → 206.
- [ ] FAIL → viết → PASS (`pytest tests/test_server_runs.py -q`).
- [ ] Commit `feat(server): read-only API over pipeline runs`.

### Task 6: frame và timeline

**Files:** Create `src/tagdrive/server/media.py`; Test `tests/test_server_media.py`

**Interfaces:**
- Produces:
	- `GET /api/runs/{run_id}/clips/{clip}/frame?camera=CAM_P_F&t=3.0&w=480` → JPEG: frame mới nhất không sau `t` (giây trục clip) của camera, thu về rộng `w` (giữ tỉ lệ); cache file ở `<run>/.web/cache/frames/`
	- `GET /api/runs/{run_id}/clips/{clip}/frame_by_idx?camera=&idx=&w=` (dùng cho 16 ảnh CoC và ảnh mẫu)
	- `GET /api/runs/{run_id}/clips/{clip}/timeline` → `{"duration_s", "cameras", "ego": {"t_s": [...], "speed_mps": [...], "yaw_deg": [...]}` (10 Hz, từ `PreparedClip` của T1)`, "lanes": {"meta_long": [...], "meta_lat": [...], "cut_in": [...], "human_cut_in": [...], "keyframes": [{"t_s", "status", "sources"}]}}`; mỗi đoạn `{"start_s", "end_s", "label"}`; làn nào chưa có output thì là `[]`

- [ ] Tests: frame t=3.0 trả `image/jpeg` rộng 480; t ngoài clip → 404; timeline có `ego.t_s` tăng dần, `lanes.cut_in` có đoạn 2.5–6.0 của tag giả, `lanes.keyframes[0].t_s == 2.5`.
- [ ] FAIL → viết → PASS → commit `feat(server): frames and clip timeline`.

### Task 7: khung frontend và trang bước chung

**Files:** Create `web/` (Vite React TS): `package.json`, `vite.config.ts` (`build.outDir = "../src/tagdrive/server/static"`, `emptyOutDir: true`, dev proxy `/api` → `127.0.0.1:8000`), `src/main.tsx`, `src/api.ts`, `src/App.tsx`, `src/components/{Sidebar,StepPage,FileView}.tsx`, `src/styles.css`; Modify `.gitignore` (thêm `!src/tagdrive/server/static/` sau dòng `dist/`; bỏ `web/node_modules`, `web/dist`); Modify `src/tagdrive/server/app.py` (mount static, route `/` trả `index.html`)

**Interfaces:**
- Consumes: route của Task 5.
- Produces: `api.ts` với `getRuns()`, `getRun(runId)`, `getFiles(runId, stepId, clip?)`, `fileUrl(runId, path)`, `frameUrl(runId, clip, camera, t, w)`; `StepPage` nhận `view?: ReactNode` để các task sau gắn phần vẽ riêng; khi không có view riêng thì `FileView` hiện ảnh, video (`<video controls>`), JSON / YAML / text theo `kind`.

- [ ] Xoá `web/dist`, `web/node_modules`, `web/tsconfig.tsbuildinfo` cũ (không thuộc git); `npm create vite`-tương đương bằng tay, `npm install`.
- [ ] Giao diện theo phác hoạ trong spec: thanh trái các bước theo khối, chọn run, chọn clip (nhãn `03/03`), trang bước: tiêu đề, `does`, input, output, trạng thái, file.
- [ ] `npm run build` → có `src/tagdrive/server/static/index.html`.
- [ ] Kiểm bằng trình duyệt: `python scripts/serve_web.py` → mở `127.0.0.1:8000`, run `2026-11-26_smoke`, bấm T1, T3, P2.1: thấy hình, video `annotated.mp4` chạy; console không lỗi. Chụp màn hình.
- [ ] Commit `feat(web): app shell and generic step page` (gồm bản build).

### Task 8: timeline và phần vẽ T1, T2, T3, T3e, P2.1

**Files:** Create `web/src/components/{Timeline,CameraGrid,SyncedVideo}.tsx`, `web/src/views/{T1View,T2View,T3View,T3eView,P21View}.tsx`

**Interfaces:**
- Consumes: `timeline`, `frame` (Task 6).
- Produces: `Timeline({lanes, durationS, cursorS, onSeek})`: SVG, mỗi làn một hàng, con trỏ kéo được; `SyncedVideo({src, cursorS, onTime})` (video và con trỏ theo nhau); `CameraGrid({runId, clip, cameras, tS})` 8 ảnh.

- [ ] T1: `CameraGrid` theo con trỏ + `calib_*.jpg` + bảng `checks.json`. T2: đường tốc độ và yaw (SVG) trên cùng trục với làn meta-action. T3: `annotated.mp4` đồng bộ timeline (làn cut-in) + `lateral.png`. T3e: video nhãn + làn tag máy và làn nhãn người + bảng TP / FP / FN, tIoU, danh sách `unlabeled`. P2.1: làn ứng viên và keyframe, bảng lý do bị bỏ.
- [ ] Build, kiểm trên run `2026-11-26_smoke` clip 03/03: kéo con trỏ ở T3 thì video nhảy theo; T2 thấy đoạn `gentle_deceleration` 1.2–6.55 s; P2.1 thấy 4 keyframe. Chụp màn hình.
- [ ] Commit `feat(web): timeline and preprocessing / keyframe views`.

### Task 9: xem mẫu P1.1, P1.2, P2.5

**Files:** Create `src/tagdrive/server/samples.py`, `tests/test_server_samples.py`, `web/src/components/{TrajectoryPlot,TokenStrip}.tsx`, `web/src/views/{SamplesView,ConversationView}.tsx`

**Interfaces:**
- Produces:
	- `GET /api/runs/{run_id}/samples?phase=1|2` → `{"count", "checks_summary", "items": [{"id", "clip_id", "t0_s", "cot"?, "cot_source"?}], "skipped": [...] (phase 2)}`
	- `GET /api/runs/{run_id}/samples/{phase}/{sample_id:path}` → `{"id", "clip_id", "t0_s", "cameras", "frames": {cam: [{"idx", "t_s"}] × 4}, "history_xyz", "future_xyz", "history_tokens", "future_tokens", "cot"?, "checks"}`
	- `TrajectoryPlot` nhìn từ trên (x tới trước hướng lên, y trái sang trái); `TokenStrip` tô 45 quá khứ / 128 tương lai.

- [ ] Tests: phase 1 của fixture có `count > 0`; một mẫu có 16 điểm quá khứ, 64 tương lai, 45 + 128 token; phase 2 mẫu có `cot`; id không tồn tại → 404.
- [ ] Web: P1.1 thanh chọn t0 → 8 camera × 4 frame, quỹ đạo, token, checks; P1.2 hiện `*_conversation.txt` và `*_tokens.txt` tô màu theo đoạn + ảnh `_input.png`, `_answer.png`; P2.5 bảng mẫu (`cot_source`) và câu bị bỏ.
- [ ] Kiểm trên run smoke (mẫu 03/03 t0 2.0 s: 6192 token, 130 tính loss như `README` của P1.2). Commit `feat: sample views for P1.1, P1.2, P2.5`.

### Task 10: CoC và duyệt (P2.2, P2.3, P2.4)

**Files:** Create `src/tagdrive/server/coc.py`, `tests/test_server_coc.py`, `web/src/views/{CocView,ReviewView}.tsx`

**Interfaces:**
- Consumes: `save_review_entry`, `refresh_review_note` (Task 4); `select_frames(clip, cfg, kf_us)` (`tagdrive.coc.vlm_input`); `labels_of`, `load_review`.
- Produces:
	- `GET /api/runs/{run_id}/coc` → `[{"clip_id", "t_us", "sentence", "structured"?, "frames": [{"idx", "t_s"}] (16), "meta_action_text", "scores": {"stage1": {...}, "stage2": {...}, "stage3": {...}}, "explanations": {...}, "review": {"verdict", "note", "corrected_coc", "reviewer"}}]`
	- `PUT /api/runs/{run_id}/review` body `{"clip_id", "t_us", "verdict", "note", "corrected_coc", "reviewer"}` → mục đã lưu; lỗi kiểm → 422

- [ ] Tests: GET ra 1 mục với 16 frame; PUT `wrong` + câu sửa → `review.yaml` đổi đúng mục, `run.yaml` note P2.4 = "1/1 câu đã duyệt (wrong 1)"; PUT verdict `bad` → 422, file không đổi.
- [ ] Web: P2.2 thẻ mỗi keyframe (16 ảnh, meta-action, câu, quyết định, thành phần); P2.3 điểm 3 lượt + giải thích; P2.4 form duyệt (verdict, ghi chú, câu sửa, tên người duyệt; nhớ tên người duyệt trong `localStorage`), nút Lưu, báo đã lưu / lỗi.
- [ ] Kiểm trên một **bản chép** của run smoke (không sửa `review.yaml` thật): chấm lại 28/02 2.2 s → file đổi đúng mục. Commit `feat: CoC views and review form`.

### Task 11: chạy bước, run mới, thêm clip, ước tính API

**Files:** Create `src/tagdrive/server/jobs.py`, `tests/test_server_jobs.py`, `web/src/components/{JobPanel,NewRunDialog,AddClipDialog,ApiConfirm}.tsx`

**Interfaces:**
- Produces:
	- `JobRunner(data_root: Path, python: str = sys.executable)`: `.start(run_id, argv: list[str]) -> dict` (từ chối khi đang có việc → 409), `.current() -> dict | None`, `.log(job_id, since: int) -> list[str]`; trạng thái ở `<run>/.web/jobs/<job_id>.json` (`{"job_id", "argv", "status": "running"|"done"|"failed", "returncode", "started", "ended"}`), log ở `<job_id>.log`; khi web khởi động lại, việc `running` mà PID đã chết → `failed`
	- `POST /api/runs` `{"mode", "clips"}` → tạo bằng `next_run_id` + `Run.open`
	- `POST /api/clips` `{"path"}` → `check_raw_clip(path) -> list[str]` (thiếu gì; cần đủ 8 `CAMERA/CAM_P_*`, CSV NAV trong `OTHERS`, và file calibration của xe có **kỳ phủ ngày của clip** (calibration dùng chung theo xe, chia kỳ theo ngày; VF6_01 hiện có một kỳ 2026-02-28 → 2026-03-20): gọi `tagdrive.data.calib.load_calibration_period(calib_dir, date)` như T1, lỗi của nó thành một dòng) rồi symlink vào `data/raw/<tên thư mục>`; trùng tên → 409
	- `POST /api/runs/{run_id}/jobs` `{"steps": [...], "overwrite": bool, "sample"?: "clip:t0"}` → map bước → script (`t1..t4` → `preprocess.py`, `p1.1`, `p1.2` → `phase1.py`, `p2.1`, `p2.4`, `p2.5` → `phase2.py`); bước train → 400
	- `POST /api/runs/{run_id}/estimate` → chạy `phase2.py p2.2 --estimate-json <run>/.web/estimate.json`, trả nội dung
	- `POST /api/runs/{run_id}/jobs/api` `{"steps": ["p2.2", "p2.3"], "confirm_total_usd"}` → chỉ chạy khi: có key, có `estimate.json`, `keyframes_hash` khớp hiện tại, `confirm_total_usd` bằng `total_usd`; không thì 400 kèm lý do
	- `GET /api/jobs/current`, `GET /api/jobs/{job_id}/log?since=`

- [ ] Tests (script giả bằng `python -c` qua tham số `python` của `JobRunner` cho phần chạy; phần map bước dùng argv): việc thứ hai khi việc đầu đang chạy → 409; `p1.3` → 400; API không có ước tính → 400; ước tính có nhưng hash lệch (sửa `keyframes.json`) → 400; tổng sai → 400; đủ điều kiện → argv chứa `--api`; `check_raw_clip` trên thư mục thiếu NAV → trả `["OTHERS/*NAV*.csv"]`; calibration không có kỳ phủ ngày của clip → một dòng nêu ngày thiếu, và `POST /api/clips` không tạo symlink.
- [ ] Web: nút Chạy / Ghi đè (hỏi lại khi bước có output), bảng log tự cuộn, trạng thái bước cập nhật khi xong; hộp Run mới (mode + clip, một dòng giải thích mode); hộp Thêm clip (đường dẫn, danh sách thiếu); ở P2.2: nút Ước tính → bảng chi phí từng keyframe → nút "Gọi API ($x.xx)".
- [ ] Kiểm end-to-end: thêm clip 03/03 từ `data/raw` dưới tên khác qua symlink, tạo run `<hôm nay>_smoke`, chạy T1 → P2.1, P1.1, P1.2 trên web; so hash output với cùng các bước chạy bằng lệnh vào run thứ hai (chỉ khác `run.yaml`, README, thời gian). **Không bấm Gọi API.**
- [ ] Commit `feat: run pipeline steps from the web`.

### Task 12: xuất mẫu

**Files:** Create `src/tagdrive/server/export.py`, `tests/test_server_export.py`, `web/src/views/ExportView.tsx`

**Interfaces:**
- Consumes: `pack_phase1(dataset_dir, out_dir, ids)`, `evenly_spaced(records, n)`.
- Produces: `POST /api/runs/{run_id}/export` `{"phase": 1|2, "ids"?: [...], "n"?: int}` → `{"out_dir", "count"}`; thư mục `data/exports/<run_id>/phase<k>_<YYYYmmdd-HHMMSS>/`; không có `ids` và `n` → tất cả mẫu.

- [ ] Tests: xuất phase 1 `n=2` → 2 mẫu, đọc lại bằng `read_samples`, ảnh có trong `clips/`; phase 2; id lạ → 422; phase 0 → 422 với thông báo "chưa có mẫu phase 0".
- [ ] Web: trang Xuất mẫu (phase, tất cả / N rải đều / tick tay, đường dẫn kết quả, một dòng chỉ tới `docs/training_handoff.md`; phase 0 ghi "chưa có mẫu").
- [ ] Commit `feat: export training samples from the web`.

### Task 13: form nhãn cut-in (T3e)

**Files:** Create `src/tagdrive/server/labels.py`, `tests/test_server_labels.py`, `web/src/views/CutInLabelForm.tsx`; Modify `web/src/views/T3eView.tsx`

**Interfaces:**
- Consumes: `save_human_labels`, `is_labeled`, `load_labels` (Task 3, 4).
- Produces: `GET /api/runs/{run_id}/clips/{clip}/cut_in_labels` → `{"labeled", "labels": [{"start_s", "enter_s"?, "end_s", "cls", "side", "start_observed"?, "note"}]}`; `PUT` cùng đường dẫn, body `{"labels": [...]}` → lưu (thêm `tag: cut_in`), lỗi kiểm → 422.

- [ ] Tests: PUT 2 đoạn → GET ra 2 đoạn, `labeled` true; `end_s < start_s` → 422, file không đổi.
- [ ] Web: form cạnh video nhãn theo phác hoạ trong spec (start / enter / end, nút "lấy t" lấy thời điểm video; loại xe; vào từ trái / phải; ô "đã chuyển động khi mới xuất hiện"; ghi chú; thêm / xoá đoạn; Lưu); lưu xong hiện nút "Chạy lại T3e" (job `t3e` có `overwrite`).
- [ ] Commit `feat: cut-in labeling form for T3e`.

### Task 14: README bàn giao và kiểm tra cuối

**Files:** Modify `README.md`, `docs/ai/requirements/2026-12-01-feature-web-ui.md` (đánh dấu tiêu chí)

- [ ] README thêm mục "Web" (cách chạy, máy cần gì) và mục "Bàn giao cho mentor" theo spec: conda env, `pip install -e ".[dev,lidar,prep,coc,train,track,web]"`, `pip install -e ../alpamayo2`, file trong `data/hf/` và `data/weights/`, key OpenAI của mentor, calibration đúng ngày, symlink (Linux / macOS), train chạy bằng script trên máy GPU.
- [ ] Cài thử trong conda env mới chỉ có Python (không Node): `pip install -e ".[...]"`, `python scripts/serve_web.py`, mở được web.
- [ ] `pytest -q` toàn bộ: PASS.
- [ ] Đi lại từng tiêu chí trong spec, đánh dấu cái đã đạt, ghi cái chưa đạt.
- [ ] Commit `docs: web usage and mentor handoff`.
