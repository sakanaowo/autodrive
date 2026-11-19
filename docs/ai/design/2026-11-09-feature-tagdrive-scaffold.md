---
phase: design
title: System Design & Architecture
description: Cấu trúc package tagdrive, interface Tag/Clip/CameraCalib/CutInTagger, luật cut-in trong không gian mét, adapter meta-action
---

# System Design & Architecture

## Architecture Overview

```mermaid
graph TD
  D[data/clip: CAMERA/CAM_P_F + Calibration_params + LIDAR_TOP] --> L[data.loaders.image_folder]
  L --> C[data.Clip<br/>front: FrameSource, calib: CameraCalib, ego?]
  C --> CI[taggers.CutInTagger]
  C -->|ego != None| MA[taggers.meta_action]
  CI -->|track: YOLO + ByteTrack| T[(tracks: khung pixel)]
  T -->|ground projection| G[(tracks: x_fwd, y_lat mét)]
  C -->|frames + tracks| LN[lane.estimate_lane<br/>BEV, vạch sơn trái + bề rộng làn]
  LN -->|left_m, right_m theo t| CI2[detect]
  G --> CI2
  CI2 -->|luật ngưỡng vật lý| TAGS[list of schema.Tag]
  MA --> TP[third_party.alpamayo_coc<br/>segment + classify + clean]
  TP --> TAGS
  TAGS --> J[tags.jsonl]
  G --> VIZ[viz: annotated.mp4, lateral.png]
  CFG[configs/cut_in.yaml] --> CI
  LZ[LIDAR_TOP .laz] -.->|ước lượng ground_z, kiểm calibration| C
```

Cấu trúc thư mục:

```
tagdrive/
├── pyproject.toml            # package tagdrive; extra [track] = ultralytics; [lidar] = laspy[lazrs]; [dev] = pytest
├── src/tagdrive/
│   ├── __init__.py           # __version__
│   ├── schema.py             # Tag, write_jsonl, read_jsonl
│   ├── data/
│   │   ├── clip.py           # Clip, EgoMotion
│   │   ├── frames.py         # FrameSource: mp4 hoặc thư mục ảnh <sec>-<nsec>.jpg
│   │   ├── calib.py          # CameraCalib, load_camera_calib, image_to_ground
│   │   ├── lidar.py          # read_laz, estimate_ground_z, project_to_image (kiểm calibration)
│   │   ├── nav.py            # load_nav_ego: NAV CSV ~100Hz -> EgoMotion 10Hz (mét cục bộ)
│   │   └── loaders/image_folder.py
│   ├── lane.py               # LaneConfig, BevMapper, estimate_lane: biên làn ego từ ảnh nhìn từ trên xuống
│   ├── taggers/
│   │   ├── cut_in.py         # CutInConfig, CutInTagger
│   │   └── meta_action.py    # EgoScenario, run_meta_action
│   ├── evaluate.py           # load_labels (YAML), evaluate: ghép tag dự đoán với nhãn người, P/R, lệch mốc
│   └── viz.py                # annotated video + biểu đồ lệch ngang theo thời gian
├── third_party/alpamayo_coc/ # copy từ NVlabs/alpamayo-coc-autolabeler@4dda809
│   ├── NOTICE.md
│   └── meta_action/...       # giữ nguyên tên package gốc để import nội bộ không phải sửa
├── configs/cut_in.yaml       # ngưỡng vật lý, dùng chung mọi clip
├── scripts/
│   ├── run_cut_in.py         # clip -> tags.jsonl
│   ├── check_calib.py        # chiếu LiDAR lên ảnh + ước lượng ground_z cho một clip
│   ├── run_meta_action.py    # NAV -> meta-action (bước 1 autolabeler) -> tags.jsonl, ego.csv, ego.png
│   ├── make_label_video.py   # video thô có đồng hồ để gán nhãn bằng mắt + file mẫu nhãn
│   └── eval_tags.py          # so outputs/<tagger>/<clip>/tags.jsonl với data/labels/<clip>.yaml
├── tests/
└── experiments/              # giữ nguyên (gồm luật pixel cũ), không import vào package
```

Stack: Python 3.12, numpy, pandas, opencv-python, PyYAML, matplotlib; ultralytics (YOLO11s + ByteTrack) ở extra `[track]`; laspy + lazrs ở extra `[lidar]`.

## Data Models

```python
@dataclass
class Tag:
    clip_id: str
    tag: str            # "cut_in", "ego.long.gentle_deceleration", "ego.lat.steer_left"
    start_s: float
    end_s: float
    confidence: float   # 0–1
    source: str         # "<tagger>@<version>", vd "cut_in_tracker@0.2.0"
    attributes: dict    # cut_in: track_id, cls, side, enter_s, start_observed, min_ttc_s, min_x_fwd_m, fully_inside, lane_*; meta-action: raw caption

@dataclass
class EgoMotion:        # 10Hz, mét cục bộ
    t: np.ndarray; x: np.ndarray; y: np.ndarray; heading: np.ndarray; speed: np.ndarray

class FrameSource:      # mp4 hoặc thư mục ảnh; t tính bằng giây từ frame đầu
    path: Path
    t0_epoch: float | None                            # epoch frame đầu (ảnh), None với video
    def timestamps(self) -> np.ndarray: ...
    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]: ...   # (t, BGR frame)

@dataclass
class CameraCalib:
    name: str                       # "CAM_P_F"
    K: np.ndarray                   # 3x3
    dist: np.ndarray                # hệ số méo (5 hoặc 8, mô hình OpenCV)
    T_cam_from_vehicle: np.ndarray  # 4x4, quy ước file: xe -> camera
    image_size: tuple[int, int]     # (w, h)
    ground_z: float                 # độ cao mặt đường trong hệ xe (m), từ LiDAR
    time_offset_s: float = 0.0      # "sensor_offset" của file (ms -> s), chưa rõ ý nghĩa dấu
    center -> np.ndarray            # property: tâm camera trong hệ xe

@dataclass
class Clip:
    clip_id: str
    front: FrameSource
    calib: CameraCalib
    ego: EgoMotion | None = None
```

Hệ toạ độ xe: x tiến, y trái, z lên (kiểm từ extrinsics: camera F nhìn +x, L nhìn +y). Thời gian dùng timestamp thật của frame.

`tracks` (DataFrame): `frame, t, id, cls, conf, x1, y1, x2, y2` + sau chiếu: `x_fwd, y_lat` (điểm giữa đáy), `y_lat_l, y_lat_r` (hai góc đáy), `cut_bottom` (đáy chạm mép dưới ảnh -> vị trí = NaN, vd nắp capô ego).

## API Design

```python
def load_camera_calib(calib_dir, camera: str, date: str, ground_z: float) -> CameraCalib: ...
def image_to_ground(calib: CameraCalib, uv: np.ndarray) -> np.ndarray: ...   # (N,2) pixel -> (N,2) [x_fwd, y_lat] mét; NaN nếu tia không chạm đất phía trước

class CutInTagger:
    VERSION = "0.2.0"
    def __init__(self, config: CutInConfig): ...
    @classmethod
    def from_yaml(cls, path) -> "CutInTagger": ...
    def track(self, clip: Clip) -> pd.DataFrame: ...      # YOLO + ByteTrack + chiếu xuống đất
    def detect(self, tracks: pd.DataFrame, clip_id: str) -> list[Tag]: ...   # chỉ dùng t, id, x_fwd, y_lat*
    def __call__(self, clip: Clip) -> list[Tag]: ...

@dataclass
class CutInConfig:          # ngưỡng vật lý, đặt một lần
    lane_half_width_m: float = 1.75   # làn ~3.5 m
    max_fwd_m: float = 25.0           # chỉ xét xe phía trước trong khoảng này
    min_fwd_m: float = 0.0
    min_out_s: float = 0.8            # ở ngoài làn ego trước đó (cùng mức tối thiểu 0.8 s của meta-action)
    min_in_s: float = 0.8             # ở trong làn ego liên tục
    start_lat_speed_mps: float = 0.2  # start = lúc bắt đầu dịch ngang về phía làn ego (paper Tab. 3)
    smooth_s: float = 0.3             # trung vị trượt theo thời gian trên vị trí đáy khung
    speed_smooth_s: float = 0.3       # cửa sổ ước lượng vận tốc ngang
    ttc_smooth_s: float = 1.0         # cửa sổ ước lượng vận tốc tiếp cận (tính từ x thô)
    min_closing_mps: float = 0.5      # tiếp cận chậm hơn -> không có TTC
    model: str = "yolo11s.pt"
    tracker: str = "bytetrack.yaml"
    conf: float = 0.25
    classes: tuple[str, ...] = ("car", "bus", "truck")   # chưa tính xe máy

@dataclass
class LaneConfig:           # yaml: mục `lane:` trong configs/cut_in.yaml
    enabled: bool = True
    x_range_m: tuple = (6.0, 20.0)    # đoạn đường phía trước dùng để tìm vạch
    y_half_m: float = 6.0
    res_m: float = 0.04               # m / pixel của ảnh BEV
    paint_contrast: float = 25        # độ sáng hơn mặt đường xung quanh (top-hat theo ngang)
    min_paint: float = 0.15           # tỉ lệ hàng có sơn tối thiểu để tính là vạch
    left_search_m: tuple = (0.3, 3.0) # vùng tìm vạch trái gần nhất
    next_gap_m: tuple = (2.5, 4.5)    # vạch trái kế tiếp cách vạch gần bao xa (để đo bề rộng làn)
    frame_step_s: float = 0.2
    smooth_s: float = 2.0             # trung vị trượt theo thời gian
    min_frames: int = 10              # ít hơn -> quay về ±lane_half_width_m

def estimate_lane(clip: Clip, tracks: pd.DataFrame, config: LaneConfig) -> pd.DataFrame: ...
    # cột: t, left_m, right_m, width_m, source ("paint" | "default")

CutInTagger.detect(tracks, clip_id, lane: pd.DataFrame | None = None)  # None -> ±lane_half_width_m

def run_meta_action(ego: EgoMotion, clip_id: str) -> list[Tag]: ...
```

CLI:
- `check_calib.py CLIP_DIR --camera CAM_P_F [--times 4 6 8] [--detect]` -> in `ground_z`, lưu ảnh chiếu LiDAR + vạch làn ±1.75 m chiếu từ mặt đất; `--detect` chạy YOLO và so khoảng cách camera (đáy khung) với LiDAR (phân vị 20% của x các điểm trong khung thu nhỏ 15%).
- `run_cut_in.py CLIP_DIR --camera CAM_P_F --config configs/cut_in.yaml [--ground-z Z] [--out DIR] [--viz]` -> `DIR/<clip_id>/tags.jsonl`, `tracks.csv`, bản sao config, tùy chọn `annotated.mp4`, `lateral.png`.

## Component Breakdown

- **schema**: dataclass + JSONL I/O, chỉ stdlib.
- **data.frames.FrameSource**: file -> video qua OpenCV; thư mục -> sort ảnh theo timestamp trong tên `<sec>-<nsec>`, bỏ file không đúng mẫu (vd `ffmpeg_input.txt`).
- **data.calib**: đọc `*_Intrinsics.json` (K, dist, size) và `*_Extrinsics_By_Dates.json` (chọn period có `valid_from <= date < valid_to`). `image_to_ground`: `cv2.undistortPoints` -> tia trong hệ camera -> đổi sang hệ xe bằng nghịch đảo `T_cam_from_vehicle` -> giao với mặt phẳng `z = ground_z`.
- **data.lidar**: `read_laz` (laspy), `to_vehicle` (extrinsics LiDAR là **cảm biến -> xe**, nằm cùng file extrinsics camera, key `LIDAR_TOP`); `estimate_ground_z` = trung vị của z thấp nhất mỗi ô 1 m trong dải đường 3 < |x| < 15 m, |y| < 3 m (vật đứng trên mặt đường nên điểm thấp nhất mỗi ô là mặt đường; bỏ vỉa hè, tường); loader lấy trung vị trên tối đa 10 sweep rải đều. `project_to_image` bỏ điểm sau camera và ngoài FOV trước khi áp méo (méo thùng mạnh gập điểm ngoài FOV vào trong ảnh).
- **data.loaders.image_folder**: `load(clip_dir, camera="CAM_P_F", ground_z=None) -> Clip`; đọc ngày từ tên clip (`YYYYMMDD_...`), nếu `ground_z` None thì ước lượng từ frame LiDAR đầu (cần extra `[lidar]`). `ego = None` (loader `vf_clip` có ego thuộc feature sau).
- **taggers.cut_in**: `track` chạy YOLO + ByteTrack trên `clip.front`, chiếu điểm giữa đáy và hai góc đáy xuống đất. `detect` theo từng `id`:
  - `inside` = `min_fwd_m <= x_fwd <= max_fwd_m` và `|y_lat| < lane_half_width_m`; `fully` = cả hai góc đáy `|y_lat_*| < lane_half_width_m`.
  - Cut-in khi có >= `min_out_s` giây ở phía trước nhưng ngoài làn ego, rồi >= `min_in_s` giây trong làn liên tục.
  - `enter_s` = frame đầu `inside`; `end_s` = frame đầu `fully`; `side` = phía so với tâm làn trước khi vào (y > tâm: trái).
  - `start_s` (theo paper Alpamayo-R1 Tab. 3: lúc xe kia bắt đầu lệch về phía làn ego): lùi từ `enter_s` chừng nào vận tốc ngang hướng vào tâm làn > `start_lat_speed_mps`. Nếu lùi tới frame đầu của track mà xe vẫn đang dịch vào thì `start_observed = False` (vd xe đi ra từ mép ảnh / đường nhánh). Paper không định nghĩa end.
  - `min_ttc_s` = min(x_fwd / vận tốc tiếp cận) trên [start, hết đoạn trong làn], chỉ khi tiếp cận > `min_closing_mps`; `None` nếu xe không lại gần. `x_fwd` tính từ gốc hệ xe (gần mặt đường, chưa biết vị trí theo trục dọc), nên TTC hơi lớn hơn thật.
  - Làm mượt `y_lat` (trung vị trượt ~0.3 s) trước khi so ngưỡng, vì đáy khung rung theo frame.
- **lane** (thêm 2026-11-09 sau E2E): ảnh CAM_P_F -> BEV (lưới mặt đất x 6–20 m, y ±6 m, chiếu bằng calibration, `cv2.remap`) -> che pixel nằm trong khung xe của `tracks` -> top-hat theo ngang (pixel sáng hơn trung bình 31 cột quanh nó) -> tỉ lệ hàng có sơn theo từng cột y -> đỉnh mạnh nhất trong `left_search_m` (vạch trái gần) và trong `[L + next_gap]` (vạch trái kế tiếp). Bề rộng làn = trung vị (L2 − L) trên cả clip; biên phải = L − bề rộng (bên phải thường là vỉa hè, không có vạch). Làm mượt L bằng trung vị trượt `smooth_s`; ít frame có vạch -> ±1.75 m.
  - Không dùng LiDAR cho biên làn (mentor nhấn mạnh tagging bằng video); vỉa hè từ LiDAR để dành nếu cần.
  - Giả định: ego không đổi làn trong clip ngắn (bề rộng làn lấy một giá trị cho cả clip).
- **taggers.cut_in.detect với `lane`**: biên trái/phải nội suy theo `t` của từng track; `inside` = `right < y_lat < left`; `fully` = cả hai góc đáy trong `[right, left]`.
- **data.nav** (2026-11-10): `Heading` của NAV là hướng la bàn (0 = Bắc, theo chiều kim đồng hồ; trùng hướng vận tốc `atan2(Ve, Vn)`), đổi sang góc toán học `90° − Heading` rồi unwrap; lat/lon -> mét (equirectangular quanh điểm đầu, x Đông, y Bắc); nội suy về 10Hz trên `[0, t_end]` tính từ frame ảnh đầu. Loader `image_folder` đọc ego nếu có `OTHERS/NAV`.
- **taggers.meta_action**: mảng numpy có thêm `.detach().cpu().numpy()` để code gốc (viết cho torch tensor) chạy nguyên, không sửa third_party. `EgoScenario` duck-type (`all_agents_names=["ego"]`, `agent_trajdata` gồm `agent_xyh (1,T,3)`, `agent_speed (1,T)`, `agent_speed_along_heading (1,T)`); gọi segment -> classify -> clean; đổi mỗi segment thành `Tag` `ego.long.<caption>` / `ego.lat.<caption>`.
- **third_party/alpamayo_coc**: copy nguyên `processor/common.py`, `processor/{longitudinal,lateral}/*`, `utils/constant.py`; trích `clean_longitudinal_segments`, `clean_lateral_segments` (+ `_safe_float`, `_weighted_avg`) từ `data_structures/ego_meta_action.py` sang `meta_action/cleaning.py`. Ghi trong `NOTICE.md`.
- **evaluate** (luồng đánh giá, thêm 2026-11-09): nhãn người là YAML mỗi clip (`tag`, `start_s`, `end_s`, tùy chọn `enter_s`, `cls`, `side`, `note`), đặt ở `data/labels/` (gitignored, không sync). Ghép: cùng clip + tag, tIoU >= 0.1, mỗi nhãn tối đa 1 dự đoán (tIoU cao nhất trước). Kết quả: TP/FP/FN, precision/recall, lệch start/enter/end (dự đoán − nhãn). Video gán nhãn không vẽ khung/làn để nhãn không bị kết quả tagger dẫn dắt.
- **viz**: vẽ khung/ID (đỏ nếu bị tag) lên video; biểu đồ `y_lat` theo thời gian với dải ±`lane_half_width_m`.

## Design Decisions

- **Luật trong không gian mét, ngưỡng vật lý** (chọn, 2026-11-09) thay vì vùng làn pixel chỉnh bằng mắt: cùng tinh thần ngưỡng meta-action của pipeline (đơn vị vật lý, đặt một lần, không phụ thuộc camera). Đổi camera/độ phân giải chỉ cần calibration, không chỉnh luật. Giả định còn lại (mặt đường phẳng, làn 3.5 m) ghi rõ trong config.
- **Chiếu bằng calibration camera, LiDAR chỉ để ước lượng `ground_z` và kiểm tra**: nhẹ, không phải đồng bộ LiDAR với từng frame. Dùng LiDAR làm nguồn khoảng cách chính để sau nếu chiếu bằng mặt phẳng sai nhiều.
- **Biên làn từ vạch sơn thay cho "ego ở giữa làn ±1.75 m"** (2026-11-09): E2E cho thấy ego lệch ~0.5 m so với tâm làn và làn rộng ~3.1 m, làm mốc cut-in trễ ~1 s. Chọn tự viết trên BEV (không thêm dependency) thay cho model lane detection có sẵn (license weights theo CULane/CurveLanes, khác camera, cài đặt nặng; xem doc implementation).
- **Bỏ video mẫu khỏi E2E**: không có calibration, bị crop và nén thời gian, lại là bản sao của chính clip thật.
- **src layout + CLI mỏng**, **copy lõi meta-action vào third_party**, **Tag JSONL**, **tách track/detect**: như trước (test luật bằng quỹ đạo mét giả, không cần GPU).
- **ultralytics ở extra `[track]`, laspy ở `[lidar]`**, import lười.

## Non-Functional Requirements

- Hiệu năng: 600 frame 1920×1536 trên RTX 3060, chấp nhận vài chục giây; không mục tiêu cứng.
- Dữ liệu: không ghi dữ liệu mentor vào git; output mặc định ra `outputs/` (gitignored).
- Tái lập: `Tag.source` chứa version tagger; CLI ghi bản sao config + `ground_z` đã dùng vào thư mục output.
