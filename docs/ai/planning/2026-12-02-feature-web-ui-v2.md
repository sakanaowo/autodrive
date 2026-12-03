---
phase: planning
title: Project Planning & Task Breakdown
description: Plan làm lại giao diện web tagdrive theo kiểu Kubeflow (canvas, chế độ run, panel ba tab, VI/EN)
---

# Web UI v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thay giao diện danh sách bước của web v1 bằng canvas pipeline dữ liệu kiểu Kubeflow (định nghĩa chung và chế độ run), panel ba tab với số đo và kiểm tra do máy tính ra, song ngữ VI/EN; giữ toàn bộ chức năng v1.

**Architecture:**
- **Backend** thêm ba phần, mọi phần khác của v1 giữ nguyên (job runner, cổng API, ghi file của người, xuất mẫu, media, video, kiểm Host):
	- `tagdrive.pipeline.graph`: đồ thị định nghĩa pipeline dữ liệu.
	- `tagdrive.pipeline.report`: số đo, kiểm tra và trạng thái của từng node trong một run.
	- Hai route đọc mới cho hai module trên.
- **Frontend** viết lại phần khung: thanh trên cùng, canvas React Flow, panel ba tab, từ điển VI/EN, popup thuật ngữ. Các màn dữ liệu của v1 được đặt vào tab Dữ liệu.

**Tech Stack:** Python 3.12, FastAPI, pytest; React 19, TypeScript, Vite, `@xyflow/react` 12.12.1. Bản build nằm ở `src/tagdrive/server/static/` và được commit.

**Spec:** `docs/ai/requirements/2026-12-02-feature-web-ui-v2.md` (user duyệt 2026-12-02). Đọc kèm requirements v1 `docs/ai/requirements/2026-12-01-feature-web-ui.md` cho các chức năng giữ nguyên.

## Global Constraints

- **Chỉ chạy local:** nghe `127.0.0.1`. Giữ `TrustedHostMiddleware(["127.0.0.1", "localhost"])`.
- **Frontend build sẵn, chạy được khi không có mạng:** không tải gì từ CDN lúc chạy. Thư viện npm duy nhất được thêm là `@xyflow/react` 12.12.1, pin đúng phiên bản.
- **Tên máy** (thư mục, file, khoá JSON, route, mã bước, mã run) viết bằng tiếng Anh snake_case. Mọi chữ hiện trên giao diện đi qua từ điển `vi` / `en`; mặc định `vi`.
- **File của người:** code không bao giờ ghi đè `review.yaml` và `human_labels/`. Web chỉ ghi qua `save_review_entry` và route labels có sẵn.
- **Gửi data ra ngoài:** chỉ được ở P2.2, P2.3, sau khi qua cổng ước tính và xác nhận của v1. Trong lúc phát triển không gọi OpenAI và không train.
- **Không có câu kết luận viết sẵn:** kết quả trên giao diện chỉ gồm số đo và kiểm tra theo quy tắc.
- **Canvas không có bước train:** P1.3, P1.4, P1.5, P2.6, P2.7 không xuất hiện trong API mới, trên canvas, hay trong panel.
- **Không dùng `git stash`, không push.** Mỗi task commit local. Test và kiểm tay chạy trên bản chép của run trong scratchpad, không bao giờ trên `data/pipeline/2026-11-26_smoke` thật.
- **Python:** `/home/sakana/miniconda3/envs/tagdrive/bin/python -m pytest`. Toàn bộ test phải qua (hiện 413).

## Review Focus

- **Run thiếu output** của một bước (chưa chạy, hoặc run cũ thiếu file mới như `summary.json` hay danh sách `skipped`): `step_report` trả metric và check rỗng kèm `available: false`, không trả 500. Test ở Task 3, Task 4.
- **Bước vừa có job lỗi nhưng vẫn còn output của lần chạy trước:** trạng thái là `failed`, không phải `run`. Test ở Task 5.
- **Đổi ngôn ngữ khi đang mở panel hoặc đang xem video:** vẫn ở đúng node, tab, clip và thời điểm. Test ở Task 6 (giữ state khi đổi `lang`).
- **Clip id dài, nhiều clip:** canvas và nhãn clip dùng `clip_label` (`03/03`), không hiện id đầy đủ. Kiểm tay ở Task 9.
- **Run ở mode smoke:** T4 hiện "Không áp dụng"; P1.1, P2.5 không đòi `split.json`. Test ở Task 5.

---

## Task 1: Đồ thị pipeline dữ liệu

**Files:** Create `src/tagdrive/pipeline/graph.py`, `src/tagdrive/server/pipeline.py`, `tests/test_pipeline_graph.py`; Modify `src/tagdrive/server/app.py` (gắn router).

**Interfaces:**
- Produces:
	- `LANES: tuple[str, ...] = ("phase0", "preprocess", "phase1", "phase2")`
	- `DATA_NODES: tuple[str, ...] = ("raw", "T1", "T2", "T3", "T3e", "T4", "P1.1", "P1.2", "E1", "P2.1", "P2.2", "P2.3", "P2.4", "P2.5", "E2")`
	- `TRAINING = frozenset({"P1.3", "P1.4", "P1.5", "P2.6", "P2.7"})`
	- `pipeline_graph() -> dict`, trả về `{"lanes": [{"id"}], "nodes": [{"id", "lane", "kind", "cost", "per_clip", "modes"}], "edges": [{"source", "target"}], "sinks": [{"lane"}]}`.
		- `kind` thuộc `"source" | "step" | "export"`; `cost` thuộc `"" | "api" | "human"`.
		- `sinks` là ô "Huấn luyện · Ngoài phạm vi" ở làn `phase1` và `phase2`.
	- `GET /api/pipeline` trả `pipeline_graph()`.
- Không có tên hiển thị ở backend: chữ nằm trong từ điển frontend (Task 6).

- [x] **Step 1: Viết test** `test_nodes_and_lanes`, `test_edges`, `test_no_training`:
	- `[n["id"] for n in g["nodes"]] == list(DATA_NODES)`.
	- Lane của từng node: `raw`, T1–T4 thuộc `preprocess`; P1.1, P1.2, E1 thuộc `phase1`; P2.1–P2.5, E2 thuộc `phase2`.
	- `{(e["source"], e["target"]) for e in g["edges"]}` đúng bằng tập sau:
		`raw→T1, raw→T3, T1→T2, T1→T4, T1→P1.1, T1→P2.1, T1→P2.2, T1→P2.3, T1→P2.5, T2→P2.1, T2→P2.2, T3→T3e, T3→P2.1, T4→P1.1, T4→P2.5, P1.1→P1.2, P1.1→E1, P2.1→P2.2, P2.2→P2.3, P2.2→P2.4, P2.2→P2.5, P2.4→P2.5, P2.5→E2`
	- Không node hay edge nào có id thuộc `TRAINING`.
	- `cost`: P2.2, P2.3 là `"api"`; T3e, P2.4 là `"human"`.
	- T4 có `modes == ["full"]`.
	- `GET /api/pipeline` trả 200, với `len(nodes) == 15`.
- [x] **Step 2: Chạy test, thấy fail** vì chưa có module.
- [x] **Step 3: Cài đặt.**
	- Edge giữa các bước lấy từ `Step.needs` trong `steps.py`, lọc bỏ id thuộc `TRAINING`.
	- Thêm cố định `raw→T1`, `raw→T3`, `P1.1→E1`, `P2.5→E2` (T3 đọc thẳng clip thô).
	- Nếu tập edge suy ra khác tập trong test thì sửa `needs` trong `steps.py` cho đúng với code đọc thật của bước, không sửa test.
- [x] **Step 4: Chạy test, thấy pass.** Chạy toàn bộ suite.
- [x] **Step 5: Commit** `feat: data pipeline graph API`.

## Task 2: Bỏ mẫu có token ngoài biên (P1.1, P2.5)

**Files:** Modify `src/tagdrive/train/export.py` (`export_phase1`), `src/tagdrive/train/phase2.py` (`export_phase2`); Test `tests/test_export_saturated.py`.

**Interfaces:**
- Produces: `checks.json` của P1.1 và P2.5 có thêm khoá `"skipped": [{"clip_id", "t0_us", "reason"}]`, với `reason == "saturated_tokens"` cho mẫu bị bỏ vì token ngoài biên.
	- P2.5 giữ các lý do sẵn có của nó trong cùng danh sách.
	- Mẫu bị bỏ không có trong `samples.jsonl`, `arrays/` hay `dataset.json`.

- [x] **Step 1: Viết test** `test_phase1_drops_saturated_sample` và `test_phase2_drops_saturated_sample`.
	- Monkeypatch `TrajTokenizer.saturated` cho trả `1` đúng ở một t0 đã chọn.
	- Assert: t0 đó không có trong `read_samples(...)[1]`; `checks.json["skipped"]` có `{"clip_id": ..., "t0_us": t0, "reason": "saturated_tokens"}`; `checks.json["num_samples"]` giảm 1.
	- Test thêm: khi không có token ngoài biên thì danh sách mẫu giống hệt trước khi sửa.
- [x] **Step 2: Chạy test, thấy fail.**
- [x] **Step 3: Cài đặt:** quyết định bỏ mẫu nằm ở chỗ `build_record` đã tính `saturated_tokens`. Bỏ mẫu trước khi ghi mảng và bản ghi.
- [x] **Step 4: Chạy test và toàn bộ suite, thấy pass.** Test cũ dựa trên `saturated_tokens == 0` vẫn phải qua.
- [x] **Step 5: Commit** `feat: drop samples with saturated trajectory tokens`.

## Task 3: Báo cáo bước, phần tiền xử lý (raw, T1–T4)

**Files:** Create `src/tagdrive/pipeline/report.py`, `tests/test_pipeline_report_preprocess.py`.

**Interfaces:**
- Produces:
	- `Metric = {"key": str, "value": float | int | str, "unit": str}`; `unit` thuộc `"" | "s" | "m" | "usd" | "count" | "ratio"`.
	- `Check = {"key": str, "passed": bool, "value": float | int, "unit": str, "op": "==" | "<=" | ">=", "threshold": float | int, "params": dict}`.
	- `step_report(run: Run, node_id: str) -> {"available": bool, "metrics": list[Metric], "checks": list[Check]}`. Khi bước chưa có output thì trả `{"available": False, "metrics": [], "checks": []}`.
	- Khoá cố định (frontend dịch theo đúng các khoá này):
		- `raw`:
			- metric: `clips`.
		- T1:
			- metric: `clips`, `valid_t0`, `poor_intervals`, `duration_s`;
			- check: `nav_poor`, `speed_mismatch`, `camera_gap`.
			- Mỗi check có `op "=="`, `threshold 0`, `value` là số đoạn vi phạm cộng trên mọi clip.
			- `params` chép từ `quality.json["thresholds"]`: `nav_poor` lấy `pos_std_max_m`, `heading_std_max_deg`; `speed_mismatch` lấy `speed_diff_max_mps`, `speed_mismatch_min_s`; `camera_gap` lấy `camera_gap_factor`.
		- T2:
			- metric: `long_segments`, `lat_segments`, và `share.<tag>` (unit `ratio`) cho từng tag;
			- check: `coverage`.
			- `coverage` có `op "=="`, `threshold 0`, `value` là tổng số giây không có nhãn dọc hoặc ngang, cộng trên các clip.
		- T3:
			- metric: `cut_in_tags`, `tracks`, `cut_in_duration_s`;
			- không có check.
		- T3e:
			- metric: `tp`, `fp`, `fn`, `precision`, `recall`, `tiou_mean`, `d_start_s`, `d_end_s`, `unlabeled_clips`;
			- không có check.
			- Lấy từ `results.json["total"]` và `results["unlabeled"]`. Metric nào không có số thì bỏ qua.
		- T4:
			- metric: `<split>.clips`, `<split>.samples` cho train, val, test;
			- check: `no_empty_split`, với `op ">="`, `threshold 1`, `value` là số clip nhỏ nhất của một tập.

- [x] **Step 1: Viết test** cho từng node, dùng run giả dựng trong `tmp_path` (mở rộng `tests/server_fixtures.py` nếu cần). Mỗi check có hai trường hợp:
	- `test_t1_checks_pass_and_fail`:
		- `quality.json` không có đoạn nào thì cả 3 check `passed`.
		- Thêm một đoạn `{"kind": "speed_mismatch", ...}` thì `speed_mismatch.passed is False`, `value == 1`, còn hai check kia vẫn `passed`.
	- `test_t2_coverage`:
		- tag phủ kín 0 tới `duration` thì `passed`;
		- chừa trống 0.5 s thì `value == 0.5` và không passed.
	- `test_t3_metrics`, `test_t3e_metrics` (có và không có `unlabeled`).
	- `test_t4_no_empty_split`: tập val rỗng thì không passed.
	- `test_missing_output_is_unavailable`: bước chưa có thư mục output thì `available is False`.
- [x] **Step 2: Chạy test, thấy fail.**
- [x] **Step 3: Cài đặt** mỗi node bằng một hàm riêng `_report_<id>`, đăng ký trong một dict. File nào thiếu thì coi là không có output, không raise.
- [x] **Step 4: Chạy test, thấy pass.**
- [x] **Step 5: Commit** `feat: step reports for preprocessing`.

## Task 4: Báo cáo bước, phase 1 và phase 2 (P1.1, P1.2, E1, P2.1–P2.5, E2)

**Files:** Modify `src/tagdrive/pipeline/report.py`, `src/tagdrive/pipeline/phase1.py` (P1.2 ghi `summary.json`); Test `tests/test_pipeline_report_phases.py`.

**Interfaces:**
- Consumes: `step_report`, `Metric`, `Check` (Task 3); khoá `skipped` (Task 2).
- Produces:
	- P1.2 ghi `<name>_summary.json` cạnh `*_tokens.txt`, nội dung `{"total_tokens", "image_tokens", "loss_tokens"}`. Run cũ không có file này thì đọc dòng đầu của `*_tokens.txt` theo mẫu `"(\d+) token, (\d+) vị trí tính loss"` và đếm token ảnh từ các dòng loại `image`.
	- Khoá:
		- P1.1:
			- metric: `samples`, `skipped.<reason>`, `decode_err_median_m`, `decode_err_max_m`;
			- không có check.
		- P1.2:
			- metric: `total_tokens`, `image_tokens`, `loss_tokens`;
			- check: `loss_tokens`, với `op "=="`, `threshold 130`.
		- E1, E2:
			- metric: `exports`, `last_samples`, `last_size_mb`.
			- Đọc từ `data/exports/<run_id>/phase<k>_*/`. Chưa xuất lần nào thì `available: False`.
		- P2.1:
			- metric: `keyframes` (status `ok`) và `dropped.<status>` cho mỗi status khác.
		- P2.2:
			- metric: `traces`, `input_tokens`, `output_tokens`, `cost_usd`;
			- token và chi phí cộng từ `usage.jsonl`, chỉ tính dòng có `step == "coc"`.
		- P2.3:
			- metric: `stage<k>.<field>`, là trung bình của mỗi trường điểm `*_score` của từng lượt;
			- không có check.
		- P2.4:
			- metric: `reviewed`, `total`, `ok`, `wrong`, `unsure`, `corrected`.
		- P2.5:
			- metric: `samples`, `skipped.<reason>`, `source.<source>`, `decode_err_median_m`, `decode_err_max_m`.

- [x] **Step 1: Viết test:**
	- `test_p1_2_loss_tokens_check`: 130 thì passed; 129 thì không passed.
	- `test_p1_2_legacy_tokens_txt`: không có `summary.json` thì đọc từ header, cho `total_tokens == 6192`, `loss_tokens == 130`.
	- `test_p1_1_and_p2_5_skipped_reasons`.
	- `test_p2_1_dropped_by_status`.
	- `test_p2_2_cost_sum`: hai dòng `cost_usd` 0.06 và 0.04 thì tổng 0.10.
	- `test_p2_4_counts`.
	- `test_export_unavailable_then_available`.
- [x] **Step 2: Chạy test, thấy fail.**
- [x] **Step 3: Cài đặt.**
- [x] **Step 4: Chạy test và toàn bộ suite, thấy pass.**
- [x] **Step 5: Commit** `feat: step reports for phase 1 and phase 2`.

## Task 5: Trạng thái node và API báo cáo run

**Files:** Modify `src/tagdrive/pipeline/report.py`, `src/tagdrive/server/runs.py`; Test `tests/test_server_report.py`.

**Interfaces:**
- Consumes: `pipeline_graph` (Task 1), `step_report` (Task 3–4), `JobRunner` (v1, `server/jobs.py`, trạng thái job ở `<run>/.web/jobs/*.json`).
- Produces:
	- `node_status(run: Run, node_id: str, jobs: list[dict]) -> str`, trả một trong `"run" | "reuse" | "running" | "failed" | "not_run" | "waiting_human" | "n_a"`.
	- Thứ tự ưu tiên:
		1. `n_a`: bước không thuộc mode của run.
		2. `running`: job đang chạy có bước này.
		3. `failed`: job gần nhất có bước này kết thúc `failed`.
		4. `waiting_human`:
			- P2.4: `reviewed < total`;
			- T3e: `unlabeled_clips > 0`.
		5. `how` trong `run.yaml`: `run` hoặc `reuse`.
		6. `not_run`.
	- `raw` là `run` khi run có ít nhất một clip. E1, E2 là `run` khi đã có ít nhất một lần xuất, ngược lại là `not_run`.
	- `GET /api/runs/{run_id}/report` trả `{"run_id", "mode", "clips", "nodes": {<id>: {"status", "failed_checks": int, **step_report}}}`.

- [x] **Step 1: Viết test:**
	- `test_status_priority`: viết job `failed` cho T1 trong khi `run.yaml` ghi `run`, thì kết quả là `failed`.
	- `test_smoke_t4_na`.
	- `test_waiting_human_p2_4`.
	- `test_report_route`: 200, có đủ 15 node, `failed_checks` đúng.
	- `test_report_unknown_run_404`.
- [x] **Step 2: Chạy test, thấy fail.**
- [x] **Step 3: Cài đặt.** Đọc job bằng hàm đọc trạng thái sẵn có trong `jobs.py`. Nếu chỉ có hàm private thì thêm một hàm công khai `list_jobs(run_dir) -> list[dict]` trong `jobs.py`, không viết đọc file trùng lặp.
- [x] **Step 4: Chạy test và toàn bộ suite, thấy pass.**
- [x] **Step 5: Commit** `feat: node status and run report API`.

## Task 6: Nền frontend: từ điển, popup thuật ngữ, thanh trên cùng, routing

**Files:** Create `web/src/i18n/{index.ts,vi.ts,en.ts}`, `web/src/glossary.ts`, `web/src/components/Term.tsx`, `web/src/components/TopBar.tsx`; Modify `web/src/App.tsx`, `web/src/api.ts`, `web/package.json` (thêm `"@xyflow/react": "12.12.1"`), `web/src/styles.css`.

**Interfaces:**
- Consumes: `GET /api/pipeline`, `GET /api/runs/{id}/report`, `GET /api/runs` (Task 1, 5; v1).
- Produces:
	- `useT(): (key: string, vars?: Record<string, string | number>) => string`.
		- Khoá bị thiếu hiện chính khoá đó.
		- `lang` lưu ở `localStorage` dưới khoá `tagdrive.lang`. Mọi truy cập `localStorage` bọc try/catch.
	- Từ điển có đủ các nhóm:
		- `lane.<id>.name|goal`;
		- `node.<id>.name|goal`, với tên và mục tiêu VI/EN chép nguyên văn từ bảng ở mục 1 của requirements;
		- `status.<status>`;
		- `metric.<node>.<key>`;
		- `check.<node>.<key>`;
		- `tab.overview|data|technical`;
		- `sink.training`;
		- `legend.*`;
		- `action.*`.
		- Khoá có hậu tố động (`share.<tag>`, `skipped.<reason>`, `dropped.<status>`, `source.<source>`, `stage<k>.<field>`) thì dịch phần đầu và giữ phần hậu tố.
	- `<Term id="t0" />`: chữ gạch chân chấm; đưa con trỏ vào (hoặc focus bằng bàn phím) thì hiện popup.
		- Nội dung popup là `glossary[id][context][lang]`. `context` lấy từ làn của node đang mở: `preprocess` / `phase1` / `phase2`, mặc định `default`.
		- `t0` có nội dung riêng cho `phase1` và `phase2` như trong requirements mục 5.
	- Route hash:
		- `#/`: định nghĩa;
		- `#/run/<run_id>`: chế độ run;
		- query `node`, `tab` (`overview|data|technical`), `clip`, `t`.
	- `TopBar` gồm: tên app, ô chọn run (có mục "Định nghĩa pipeline"), nút "Run mới" (mở dialog ở Task 10), nút chuyển VI/EN.

- [x] **Step 1:** Thêm dependency, `npm --prefix web install`. Kiểm `package-lock.json` có đúng `@xyflow/react@12.12.1`.
- [x] **Step 2:** Cài đặt các phần trên. Gỡ `Sidebar.tsx`, `StepPage.tsx` khỏi `App` (xoá file ở Task 9 khi không còn chỗ nào dùng).
- [x] **Step 3: Kiểm tra:**
	- `npm --prefix web run build` qua (`tsc --noEmit` không lỗi).
	- Kiểm tay trên server scratch (port 8765): đổi VI/EN thì giữ nguyên route hash (node, tab, clip, t); popup `t0` hiện khi rê chuột và khi focus bằng Tab.
- [x] **Step 4: Commit** `feat(web): i18n, glossary popups, top bar and routing` (gồm bản build).

## Task 7: Canvas React Flow

**Files:** Create `web/src/canvas/{PipelineCanvas.tsx,NodeCard.tsx,layout.ts}`; Modify `web/src/App.tsx`, `web/src/styles.css`.

**Interfaces:**
- Consumes: `pipeline_graph`, `report` (Task 1, 5); `useT`, route (Task 6).
- Produces: `<PipelineCanvas graph report? selected onSelect />`.
	- `report` không có: chế độ định nghĩa. Có: chế độ run.
	- `layout.ts` xuất `POSITIONS: Record<nodeId, {x, y}>`, đặt cố định theo làn.
		- Làn `phase0` có một ô "Chưa thực hiện" viền đứt.
		- Mỗi làn có nhãn tên và mục tiêu ở bên trái.
		- Cuối làn `phase1`, `phase2` có ô sink viền đứt, không bấm được.
- Hành vi:
	- `nodesDraggable=false`, `nodesConnectable=false`; cho kéo và zoom khung nhìn; có `Controls`; `fitView` khi tải.
	- Mũi tên mặc định opacity 0.25. Khi chọn một node, mũi tên vào và ra của nó opacity 1 và dày hơn.
	- `NodeCard` gồm: tên và mục tiêu theo ngôn ngữ, mã bước nhỏ ở góc, biểu tượng chi phí (`api`, `human`); E1/E2 có biểu tượng gói và viền màu nhấn.
	- Ở chế độ run, nền hoặc viền thẻ theo `status`, cộng huy hiệu `failed_checks` khi lớn hơn 0.
	- Chú giải ở dưới canvas: biểu tượng, viền đứt, và các màu trạng thái (màu chỉ hiện ở chế độ run).

- [x] **Step 1:** Cài đặt.
- [x] **Step 2: Kiểm tra:**
	- Build qua.
	- Kiểm tay trên run chép:
		- 15 node và 23 mũi tên;
		- bấm T1 thì 8 mũi tên của T1 đậm lên;
		- ở chế độ run, T4 hiện "Không áp dụng" (mode smoke), P2.4 có màu đúng với số câu đã duyệt;
		- đổi VI/EN thì đổi toàn bộ chữ trên canvas.
	- Chụp màn hình đưa vào báo cáo task.
- [x] **Step 3: Commit** `feat(web): pipeline canvas`.

## Task 8: Panel node: định nghĩa, Tổng quan, Kỹ thuật

**Files:** Create `web/src/panel/{NodePanel.tsx,DefinitionPanel.tsx,OverviewTab.tsx,TechnicalTab.tsx}`; Modify `web/src/App.tsx`.

**Interfaces:**
- Consumes: `report.nodes[id]` (Task 5); file list `GET /api/runs/{id}/steps/{step}/files?clip=` và job log (v1); `useT`, `Term` (Task 6).
- Produces: `<NodePanel nodeId runId? />`. Canvas thu hẹp sang trái (khoảng 35% chiều rộng), panel chiếm phần còn lại; bỏ chọn node thì panel đóng.
	- **`DefinitionPanel`** (chưa chọn run), gồm:
		- mục tiêu;
		- đầu vào, đầu ra: tên artifact lấy từ `inputs` / `outputs` của `steps.json`, hiện như mã, không dịch;
		- danh sách kiểm tra (nhãn từ `check.<node>.<key>`);
		- danh sách số đo;
		- nguồn paper, theo cột "Nguồn" ở bảng mục 3 của requirements, đặt trong từ điển dưới `source.<node>`.
	- **Đầu panel ở chế độ run:**
		- tên, mã bước, nhãn trạng thái;
		- đúng một nút chính (`action.run` / `action.rerun` / `action.estimate` / `action.export` / `action.new_run`), nối vào hành động ở Task 10.
	- **`OverviewTab`:**
		- thẻ số đo, hiện mọi metric theo thứ tự trả về, định dạng theo `unit`;
		- bảng kiểm tra với các cột Kiểm tra, Ngưỡng (`op` + `threshold` + `params` đã định dạng), Kết quả, Đạt / Không đạt;
		- dòng nguồn.
		- Khi `available` là false thì chỉ hiện một dòng "Chưa có kết quả".
	- **`TechnicalTab`:** ba nhóm gập lại mặc định.
		- Đầu ra: gom theo loại file, tiêu đề hiện "N loại · M file"; mở ra thì dùng `FileView` của v1.
		- Tham số: các file config liên quan.
		- Log: job gần nhất của bước.

- [x] **Step 1:** Cài đặt.
- [x] **Step 2: Kiểm tra:**
	- Build qua.
	- Kiểm tay:
		- T1 hiện 4 thẻ số và 3 dòng kiểm tra;
		- P1.2 hiện kiểm tra `loss_tokens` Đạt;
		- bước chưa chạy hiện "Chưa có kết quả";
		- tab Kỹ thuật của T1 clip 03/03 gập lại và ghi số file.
- [x] **Step 3: Commit** `feat(web): node panel overview and technical tabs`.

## Task 9: Tab Dữ liệu: đặt lại các màn v1

**Files:** Create `web/src/panel/DataTab.tsx`; Modify các view trong `web/src/views/` (bỏ phần tiêu đề và chữ giải thích trùng với panel, thêm chú giải màu qua `useT`); Delete `web/src/components/{Sidebar,StepPage}.tsx` cùng phần CSS không còn dùng.

**Interfaces:**
- Consumes: các view của v1: `T1View`, `T2View`, `T3View`, `T3eView` + `CutInLabelForm`, `SamplesView`, `ConversationView`, `P21View`, `CocView`, `ReviewView`. Props `{runId, clip, files}` giữ như cũ.
- Produces: `DATA_VIEWS: Record<nodeId, Component>` theo cột "Tab Dữ liệu" ở bảng mục 3 của requirements.
	- Ô chọn clip dùng `clip_label`. Node không theo clip (P1.2, P2.2–P2.5, E1, E2) thì không có ô này.
	- Mỗi hình hoặc video chính có đúng một dòng chú giải màu.

- [x] **Step 1:** Cài đặt. Chữ cứng tiếng Việt trong các view chuyển hết sang từ điển (grep `web/src/views` cho chữ có dấu tiếng Việt nằm ngoài từ điển: kết quả phải rỗng).
- [x] **Step 2: Kiểm tra:**
	- Build qua.
	- Kiểm tay trên run chép:
		- T3 phát video và timeline đồng bộ;
		- T3e lưu được nhãn (trên bản chép);
		- P2.4 lưu được một câu duyệt, `review.yaml` chỉ đổi đúng mục đó;
		- P1.1 hiện mẫu;
		- console không có lỗi.
	- Chụp màn hình T3 và P2.4.
- [x] **Step 3: Commit** `feat(web): data tab reuses v1 views`.

## Task 10: Hành động: Run mới, chạy bước, ước tính và gọi API, xuất

**Files:** Create `web/src/components/RunDialog.tsx`; Modify `web/src/panel/NodePanel.tsx`, `web/src/components/ApiConfirm.tsx`, `web/src/views/ExportView.tsx`; Delete `NewRunDialog.tsx`, `AddClipDialog.tsx`, `JobPanel.tsx` (phần còn dùng được thì chuyển vào panel).

**Interfaces:**
- Consumes (giữ route v1): `POST /api/runs`, `POST /api/clips`, `POST /api/runs/{id}/jobs`, `POST /api/runs/{id}/estimate`, `POST /api/runs/{id}/jobs/api`, `POST /api/runs/{id}/export`, `GET /api/jobs/current`, `GET /api/jobs/{id}/log`.
- Produces:
	- **`RunDialog`:**
		- danh sách "Clip dữ liệu thô" (đọc `data/raw`; thêm route `GET /api/clips` nếu v1 chưa có, có test) để tick chọn;
		- ô "Thêm thư mục clip" gọi `POST /api/clips` và hiện danh sách thiếu nếu có;
		- chọn mode kèm một dòng giải thích;
		- nút "Tạo run".
	- **Nút chính của panel:**
		- Chạy / Chạy lại: hỏi xác nhận khi bước đã có output, và khi đó gửi `overwrite: true`;
		- P2.2, P2.3: dùng `ApiConfirm` ("Ước tính chi phí" rồi "Gọi API ($x.xx)");
		- E1, E2: form xuất của v1 nằm trong tab Dữ liệu, còn nút chính chuyển sang tab đó;
		- `raw`: mở `RunDialog`.
	- Trong lúc job chạy, node chuyển `running` (làm mới `report` mỗi 2 s khi có job); xong thì làm mới report và dữ liệu đang mở.

- [x] **Step 1:** Nếu thêm `GET /api/clips`: viết test trước (`test_list_raw_clips`, liệt kê đúng các thư mục trong `data/raw`, không đi theo đường dẫn ngoài `data_root`), xem fail, rồi cài đặt.
- [x] **Step 2:** Cài đặt frontend.
- [x] **Step 3: Kiểm tra end-to-end trên data root scratch:**
	- thêm clip 03/03 dưới tên khác qua dialog;
	- tạo run smoke;
	- chạy T1 → P2.1, P1.1, P1.2 từ panel; canvas đổi màu theo tiến trình;
	- ước tính P2.2 hiện bảng chi phí (**không bấm Gọi API**);
	- xuất E1 thành công;
	- toàn bộ suite qua.
- [x] **Step 4: Commit** `feat(web): run dialog and node actions`.

## Task 11: README, tiêu chí, kiểm tra cuối

**Files:** Modify `README.md`, `docs/ai/requirements/2026-12-02-feature-web-ui-v2.md` (đánh dấu tiêu chí).

- [x] **Step 1:** README:
	- thay phần hướng dẫn dùng web bằng giao diện mới: canvas định nghĩa, chế độ run, panel ba tab, Run mới, VI/EN;
	- giữ nguyên phần bàn giao của v1.
- [x] **Step 2:** Cài thử trong conda env mới chỉ có Python 3.12 (`pip install -e ".[web]"`, không Node):
	- `serve_web.py` mở được `/`, `/api/pipeline`, `/api/runs/<id>/report`;
	- dừng server, xoá env;
	- chạy từng lệnh một, không dùng vòng lặp cài.
- [x] **Step 3:** Toàn bộ test qua.
- [x] **Step 4:** Đi lại từng tiêu chí trong requirements. Đánh `[x]` kèm bằng chứng (tên test, commit, hoặc ảnh chụp), còn lại để `[ ]` kèm ghi chú.
- [x] **Step 5: Commit** `docs: web v2 usage and handoff`.
