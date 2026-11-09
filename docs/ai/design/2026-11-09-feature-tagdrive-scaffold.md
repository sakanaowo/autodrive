---
phase: design
title: System Design & Architecture
description: Cấu trúc package tagdrive, interface Tag/Clip/CutInTagger, adapter meta-action
---

# System Design & Architecture

## Architecture Overview

```mermaid
graph TD
  V[mp4 / thư mục ảnh camera] --> L[data.loaders]
  L --> C[data.Clip<br/>front: FrameSource, crop, ego?]
  C --> CI[taggers.CutInTagger]
  C -->|ego != None| MA[taggers.meta_action]
  CI -->|track| T[(tracks DataFrame)]
  T -->|detect| TAGS[list of schema.Tag]
  MA --> TP[third_party.alpamayo_coc<br/>segment + classify + clean]
  TP --> TAGS
  TAGS --> J[tags.jsonl]
  T --> VIZ[viz: annotated.mp4, lateral.png]
  CFG[configs/*.yaml] --> CI
```

Cấu trúc thư mục:

```
tagdrive/
├── pyproject.toml            # package tagdrive; extra [track] = ultralytics; extra [dev] = pytest
├── src/tagdrive/
│   ├── __init__.py           # __version__
│   ├── schema.py             # Tag, write_jsonl, read_jsonl
│   ├── data/
│   │   ├── clip.py           # Clip, EgoMotion
│   │   ├── frames.py         # FrameSource: mp4 hoặc thư mục ảnh <sec>-<nsec>.jpg
│   │   └── loaders/{video_only,image_folder}.py
│   ├── taggers/
│   │   ├── cut_in.py         # CutInConfig, Corridor, CutInTagger
│   │   └── meta_action.py    # EgoScenario, run_meta_action
│   └── viz.py                # annotated video + lateral plot
├── third_party/alpamayo_coc/ # copy từ NVlabs/alpamayo-coc-autolabeler@4dda809
│   ├── NOTICE.md
│   └── meta_action/...       # giữ nguyên tên package gốc để import nội bộ không phải sửa
├── configs/cut_in/{sample_data_1,vf6_cam_p_f}.yaml
├── scripts/run_cut_in.py
├── tests/
└── experiments/              # giữ nguyên, không import vào package
```

Stack: Python 3.12, numpy, pandas, opencv-python, PyYAML, matplotlib; ultralytics (YOLO11s + ByteTrack) trong extra `[track]`.

## Data Models

```python
@dataclass
class Tag:
    clip_id: str
    tag: str            # "cut_in", "ego.long.gentle_deceleration", "ego.lat.steer_left"
    start_s: float
    end_s: float
    confidence: float   # 0–1
    source: str         # "<tagger>@<version>", vd "cut_in_tracker@0.1.0"
    attributes: dict    # cut_in: track_id, cls, side, enter_s; meta-action: raw caption

@dataclass
class EgoMotion:        # 10Hz, mét cục bộ
    t: np.ndarray; x: np.ndarray; y: np.ndarray; heading: np.ndarray; speed: np.ndarray

class FrameSource:      # mp4 hoặc thư mục ảnh; t tính bằng giây từ frame đầu
    path: Path
    def timestamps(self) -> np.ndarray: ...          # video: i / fps; ảnh: parse <sec>-<nsec> - t0
    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]: ...   # (t, BGR frame)
    t0_epoch: float | None                            # epoch của frame đầu (ảnh), None với video

@dataclass
class Clip:
    clip_id: str
    front: FrameSource
    crop: tuple[int, int, int, int] | None = None   # w, h, x, y
    ego: EgoMotion | None = None
```

Thời gian dùng **timestamp thật của frame** (không giả định fps cố định), để ảnh 30Hz có jitter và video đều xử lý giống nhau.

`tracks` (DataFrame, đầu ra `CutInTagger.track`): `frame, t, id, cls, conf, x1, y1, x2, y2`.

JSONL: mỗi dòng `json.dumps(asdict(tag))`.

## API Design

```python
class CutInTagger:
    VERSION = "0.1.0"
    def __init__(self, config: CutInConfig): ...
    @classmethod
    def from_yaml(cls, path) -> "CutInTagger": ...
    def track(self, clip: Clip) -> pd.DataFrame: ...          # cần ultralytics + GPU (CPU vẫn chạy được)
    def detect(self, tracks: pd.DataFrame, clip_id: str) -> list[Tag]: ...   # thuần numpy/pandas, dùng cột t
    def __call__(self, clip: Clip) -> list[Tag]: ...

@dataclass
class CutInConfig:
    corridor_left: tuple[tuple[float, float], tuple[float, float]]
    corridor_right: tuple[tuple[float, float], tuple[float, float]]
    y_min: float = 760
    min_out_s: float = 0.4     # thời gian gần-ngoài vùng trước đó (giây, không phải số frame)
    min_in_s: float = 0.4      # thời gian trong vùng liên tục
    approach_px: float = 250
    model: str = "yolo11s.pt"
    tracker: str = "bytetrack.yaml"
    conf: float = 0.25
    classes: tuple[str, ...] = ("car", "bus", "truck")

def run_meta_action(ego: EgoMotion, clip_id: str) -> list[Tag]: ...
```

CLI: `run_cut_in.py VIDEO --config YAML [--crop w:h:x:y] [--out DIR] [--viz]` -> `DIR/<clip_id>/tags.jsonl`, `tracks.csv`, tùy chọn `annotated.mp4`, `lateral.png`.

## Component Breakdown

- **schema**: dataclass + JSONL I/O, không phụ thuộc gì ngoài stdlib.
- **data.frames.FrameSource**: phát hiện loại theo đường dẫn (file -> video qua OpenCV; thư mục -> sort ảnh `*.jpg`/`*.png` theo timestamp trong tên, bỏ file không đúng mẫu như `ffmpeg_input.txt`).
- **data.loaders.video_only**: `load(path, crop=None) -> Clip` (clip_id = stem file, ego = None).
- **data.loaders.image_folder**: `load(dir, clip_id=None, crop=None) -> Clip` (clip_id mặc định = tên thư mục clip cha của `CAMERA/`, ego = None). Loader `vf_clip` có ego thuộc feature sau.
- **taggers.cut_in**: logic từ `experiments/track_cutin.py`, tách `track` (I/O + model) khỏi `detect` (luật). Luật giữ nguyên spike nhưng ngưỡng tính bằng giây: `inside` = gần (y2 >= y_min) và điểm giữa đáy trong hình thang; cần >= `min_out_s` giây gần-ngoài trước đó, rồi >= `min_in_s` giây trong liên tục; `start` lùi tới khi cách vùng < `approach_px`; `end` = frame đầu cả hai góc đáy trong vùng.
- **taggers.meta_action**: `EgoScenario` duck-type gồm `all_agents_names=["ego"]` và `agent_trajdata = {agent_xyh (1,T,3), agent_speed (1,T), agent_speed_along_heading (1,T)}` (numpy). Gọi segment -> classify -> clean của longitudinal và lateral, đổi mỗi segment thành `Tag` với tên `ego.long.<caption>` / `ego.lat.<caption>`.
- **third_party/alpamayo_coc**: copy nguyên `processor/common.py`, `processor/longitudinal/*`, `processor/lateral/*`, `utils/constant.py`. `clean_longitudinal_segments`, `clean_lateral_segments` (+ helper `_safe_float`, `_weighted_avg`) **trích** từ `data_structures/ego_meta_action.py` sang `meta_action/cleaning.py` vì file gốc import lane/trajdata. Ghi rõ trong `NOTICE.md`.
- **viz**: vẽ khung/ID/vùng làn lên video và biểu đồ khoảng cách tới vùng làn theo thời gian.

## Design Decisions

- **src layout + CLI mỏng** (chọn) thay vì script theo bước hoặc framework plugin: import gọn, test được, không thừa (YAGNI).
- **Copy lõi vào third_party** thay vì `pip install -e` repo gốc (kéo trajdata, hydra, openai) hay tự viết lại (dễ lệch bản gốc). `third_party/` được thêm vào package qua `pyproject` (package-dir) để import `meta_action.*` như gốc.
- **Tag JSONL dataclass** thay vì OpenLABEL ngay: đơn giản, đủ cho đánh giá precision/recall; chuyển đổi sau.
- **Tách track/detect**: test luật không cần GPU; cùng `tracks.csv` có thể chạy lại luật với config khác.
- **Tham số trong YAML**: mỗi nguồn video một config; config đi kèm kết quả để truy được version. `vf6_cam_p_f.yaml` = vùng làn của `sample_data_1.yaml` quy đổi toạ độ (cùng camera CAM_P_F: x × 1920/1348, y × 1536/1080, không crop), `min_*_s` = 0.6 s (0.4 s video mẫu × 1.5).
- **Ngưỡng theo giây, thời gian theo timestamp frame**: video mẫu là CAM_P_F bị nén 1.5 lần và 25fps, data thật 30Hz; ngưỡng theo số frame sẽ sai khi đổi nguồn.
- **ultralytics ở extra `[track]`**, import lười trong `track()`: phần còn lại không dính AGPL.

## Non-Functional Requirements

- Hiệu năng: không mục tiêu cứng; tham chiếu spike ~ vài giây cho video 6s/151 frame trên RTX 3060.
- Bảo mật / dữ liệu: không ghi dữ liệu mentor vào git; output mặc định ra `outputs/` (gitignored).
- Tái lập: `Tag.source` chứa version tagger; CLI ghi bản sao config vào thư mục output.
