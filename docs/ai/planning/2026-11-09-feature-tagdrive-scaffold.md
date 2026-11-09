---
phase: planning
title: Project Planning & Task Breakdown
description: Thứ tự task cho scaffold tagdrive, CutInTagger và adapter meta-action
---

# Project Planning & Task Breakdown

## Milestones

- [ ] M1: Package cài được, `schema` + `data` có test (task 1.1–1.3)
- [ ] M2: `CutInTagger` + CLI tái hiện spike trên video mẫu và chạy đúng trên ảnh CAM_P_F thật (task 2.1–2.4)
- [ ] M3: third_party meta-action + adapter có test (task 3.1–3.2)
- [ ] M4: README, docs implementation, commit trên `dev` (task 4.1–4.2)

## Task Breakdown

Mỗi task làm theo TDD (viết test trước khi có test được), commit nhỏ trên nhánh `dev`.

### Phase 1: Foundation

- [ ] **1.1 Khung package.** `pyproject.toml` (src layout, extra `[track]` = ultralytics, `[dev]` = pytest), `src/tagdrive/__init__.py`, `tests/`, cài `pip install -e ".[dev]"` trong conda env `tagdrive`.
  Kiểm: `python -c "import tagdrive"`; `pytest` chạy (0 test). Phụ thuộc: không.
- [ ] **1.2 `schema.Tag` + JSONL.** Kiểm: test schema (ghi/đọc vòng, file rỗng). Phụ thuộc: 1.1.
- [ ] **1.3 `data`: `EgoMotion`, `FrameSource`, `Clip`, loaders `video_only`, `image_folder`.** Kiểm: test data (độ dài mảng ego, ảnh giả có file lạ, mp4 nhỏ sinh trong test, clip_id từ thư mục cha). Phụ thuộc: 1.1.

### Phase 2: CutInTagger

- [ ] **2.1 `CutInConfig` + `Corridor` + `from_yaml`.** Kiểm: test đọc YAML; `signed_dist` âm trong vùng, dương ngoài vùng. Phụ thuộc: 1.1.
- [ ] **2.2 `CutInTagger.detect` (luật, ngưỡng theo giây).** Port luật từ `experiments/track_cutin.py`, đầu ra `list[Tag]`. Kiểm: 6 test luật (vào từ phải, sẵn trong làn, chạm mép, xe xa, bảng rỗng, 25 vs 30fps). Phụ thuộc: 1.2, 2.1.
- [ ] **2.3 `CutInTagger.track` + `__call__` + `viz`.** Import ultralytics lười; `tracks` có cột `t` từ `FrameSource`. Kiểm: chạy thật ở 2.4. Phụ thuộc: 1.3, 2.2.
- [ ] **2.4 CLI `scripts/run_cut_in.py` + 2 config.** `sample_data_1.yaml` (giá trị spike, min_*_s = 0.4) và `vf6_cam_p_f.yaml` (quy đổi toạ độ, min_*_s = 0.6). Ghi `tags.jsonl`, `tracks.csv`, bản sao config, tùy chọn `annotated.mp4` + `lateral.png`.
  Kiểm: E2E video mẫu (1 tag, 0.8/2.28/3.84 s ± 0.04) và E2E ảnh thật (1 tag, ≈ 3.8/6.0/8.3 s ± 0.5). Phụ thuộc: 2.3.

### Phase 3: Meta-action

- [ ] **3.1 Copy third_party.** `processor/common.py`, `processor/{longitudinal,lateral}/*`, `utils/constant.py` từ `alpamayo-coc-autolabeler@4dda809`; trích `clean_longitudinal_segments`, `clean_lateral_segments` + helper sang `meta_action/cleaning.py`; `NOTICE.md`. Kiểm: `import meta_action.processor.longitudinal.segmentation` không kéo trajdata (test integration). Phụ thuộc: 1.1.
- [ ] **3.2 Adapter `run_meta_action`.** `EgoScenario` duck-type -> segment/classify/clean -> `Tag` `ego.long.*` / `ego.lat.*`. Kiểm: test phanh mạnh, rẽ trái, tag nằm trong khoảng thời gian. Phụ thuộc: 1.2, 1.3, 3.1.

### Phase 4: Integration & Polish

- [ ] **4.1 README + doc implementation.** Cách cài env, chạy CLI, kết quả E2E thật, khác biệt so với spike. Phụ thuộc: 2.4, 3.2.
- [ ] **4.2 Kiểm tra cuối.** `pytest -q` toàn bộ, `ai-devkit lint --feature tagdrive-scaffold`, `git status` sạch (không lọt data/media). Hỏi user trước khi push `dev`. Phụ thuộc: tất cả.

## Dependencies

- 1.1 -> mọi task. 2.x và 3.x độc lập nhau sau Phase 1 (làm 2.x trước vì mentor ưu tiên class cut-in).
- 2.4 E2E cần `../temp/sample_data_1.mp4` và `../data/<clip>/CAMERA/CAM_P_F` (có trên PC, không có trên laptop).
- Không phụ thuộc mạng ngoài, trừ lần đầu ultralytics tải `yolo11s.pt` (đã có trong `experiments/`, sẽ trỏ config tới đó hoặc để tải lại).

## Timeline & Estimates

- Phase 1: ~1 giờ. Phase 2: ~2 giờ (E2E ảnh thật có thể cần chỉnh vùng làn). Phase 3: ~1 giờ. Phase 4: ~30 phút.

## Risks & Mitigation

- **Vùng làn quy đổi không khớp ảnh thật** (CAM_P_F không crop, có thể méo ống kính khác video mẫu): xem `lateral.png`/`annotated.mp4`, chỉnh config, ghi giá trị cuối vào doc implementation.
- **E2E ảnh thật tag nhầm** (20 s dài hơn, nhiều xe hơn): ghi nhận thay vì ép tham số khớp; đây là thông tin cho mentor.
- **Code third_party còn import ẩn** (lane, trajdata): test import độc lập ở 3.1 bắt sớm.
- **ultralytics AGPL**: chỉ ở extra `[track]`, import lười.

## Resources Needed

- Conda env `tagdrive` (đã có torch CUDA, ultralytics, pandas, pyyaml; cần thêm pytest, matplotlib nếu thiếu).
- RTX 3060 cho E2E; test đơn vị chạy CPU.
