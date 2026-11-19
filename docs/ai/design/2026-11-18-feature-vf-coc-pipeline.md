---
phase: design
title: System Design & Architecture
description: Thiết kế pipeline gán CoC cho clip VF (keyframe, VLM qua OpenAI Responses API, 3 lượt kiểm tra) và ghép mẫu C dạng thô
---

# System Design & Architecture

## Architecture Overview

```mermaid
graph TD
  P[("data/processed/&lt;clip&gt;/<br/>clip chuẩn (A)")] --> KF[coc.keyframes]
  CI["outputs/cut_in/&lt;clip&gt;/tags.jsonl<br/>(scripts/run_cut_in.py)"] --> KF
  KF -->|meta-action trên egomotion prep, 10 Hz| KF
  KF --> VI[coc.vlm_input<br/>16 JPG CAM_P_F + text]
  VI --> CL[coc.label<br/>prompt CoC]
  CL --> OA[coc.openai_client<br/>Responses API]
  CL --> Y[("cot_&lt;ts&gt;.yaml")]
  Y --> VA[coc.validate<br/>3 lượt]
  VI --> VA
  VA --> OA
  VA --> E[("coc_eval_stage{1,2,3}_*.jsonl/json")]
  P --> S[coc.sample<br/>mẫu B tại t0 + CoC + 64×2]
  Y --> S
  E --> S
  S --> C[("samples/&lt;ts&gt;.npz + .json<br/>mẫu C")]
```

- Package con mới `tagdrive.coc`. Dùng lại: `prep.sample.PreparedClip` (đọc clip chuẩn, chỉ mục ảnh, mẫu B), `taggers.meta_action.run_meta_action` (meta-action đã vendor), `schema.read_jsonl` (tag cut-in).
- `CutInTagger` **không** chạy trong pipeline này: nó cần YOLO + GPU và đã có CLI riêng. Pipeline đọc `tags.jsonl` mà `scripts/run_cut_in.py` ghi ra (clip 03/03 đã có ở `outputs/cut_in/`; clip 28/02 chạy lại vì `CAM_P_F` vừa được cập nhật).
- Thư viện mới, gom vào extra `coc` trong `pyproject.toml`: `openai`, `pydantic`, `torch`. Gói `alpamayo2_super` (cho `traj_to_action`) cài editable từ `../alpamayo2` (env `tagdrive` đã cài sẵn), import lười chỉ ở `coc.sample`.

## Data Models

### Thư mục đầu ra

```
data/coc/<run>/                         vd data/coc/terra-medium/
  run.yaml                              model, reasoning effort, nguồn prompt, commit tagdrive, tổng chi phí
  usage.jsonl                           mỗi lượt gọi API một dòng (keyframe, bước, token, chi phí, thời gian, lỗi)
  coc_eval_stage1_evidence.jsonl/.json  như repo: một bản ghi mỗi nhãn, ở cấp run (gom mọi clip)
  coc_eval_stage2_behavior.jsonl/.json
  coc_eval_stage3_causal.jsonl/.json
  <clip_id>/
    keyframes.json
    cot_<event_start_timestamp>.yaml    định dạng autolabeler
    samples/<t0_us>.npz                 mẫu C, phần mảng
    samples/<t0_us>.json                mẫu C, phần text + metadata
```

Bố cục `<run>/<clip_id>/cot_<ts>.yaml` giống `<exp>/<clip_id>/` của repo, nên script kiểm tra của repo cũng đọc được.

### `keyframes.json`

Danh sách, mỗi phần tử:

| Khoá | Ý nghĩa |
|---|---|
| `t_us` | Mốc keyframe trên trục clip (µs); là `event_start_timestamp` và t0 của mẫu C |
| `sources` | Danh sách nguồn, vd `[{"kind": "meta_action", "tag": "ego.long.gentle_acceleration", "start_s": 5.7, "duration_s": 3.1}]` hoặc `[{"kind": "cut_in", "track_id": 20, "start_s": 0.90, "enter_s": 6.30, "start_observed": false}]` |
| `clamped_from_us` | Mốc gốc nếu đã dời (cut-in 0.90 s -> 2.0 s), không có thì `null` |
| `status` | `ok` hoặc lý do bỏ (`window_outside_clip`, `invalid_sample: …`, `quality: camera_gap …`) |

Keyframe bị bỏ vẫn ghi lại để biết vì sao.

### `cot_<ts>.yaml` (theo `CoCAgent` của repo)

| Khoá | Nội dung |
|---|---|
| `event_start_frame` | `round(t_us / 100_000)` (frame 10 Hz như repo) |
| `event_start_timestamp` | `t_us` |
| `coc_prompt_version` | `PROMPT_VERSION` của prompt đã copy (`coc_autolabeling_release`); bên train sửa prompt thì đổi giá trị này |
| `final_content` | `{"ego_behavior_schema": {"effect_on_ego_behavior": "<câu CoC>"}}` |
| `prompt` | 8 tin nhắn; tin ảnh thay bằng danh sách `[<file JPG>, ts=<µs>]` như repo (không nhét base64 vào YAML) |
| `model_usage` | token vào / ra / suy luận / cache, chi phí ước tính |
| `extra` (thêm, repo không có) | `model`, `reasoning_effort`, `response_id`, `keyframe_sources`, `frame_times_us` |

### Bản ghi kiểm tra (một dòng trong `coc_eval_stage<n>_*.jsonl`)

Giữ các trường repo dùng để ghép: `clip_id`, `event_timestamp`, `coc_label`, `yaml_path`, `ok`, `evaluation` (các trường điểm của `EVAL_KEYS` + `explanation`), `parse_error`, `model_response_raw`, `evaluator_model_name`. Thêm: `frame_times_us`, `usage`. File `.json` là mảng các bản ghi, dựng lại từ `.jsonl` cuối mỗi lần chạy (như `finalize_json_from_jsonl`).

### Mẫu C

Theo paper Eq. 9: quan sát (o), lý do (CoC), hành động (a). Ảnh **không** chép vào mẫu: 8 camera × 4 ảnh × 1920×1536 là ~280 MB mỗi mẫu; mẫu chỉ giữ chỉ mục, bên train đọc JPG gốc.

`samples/<t0_us>.npz`:

| Khoá | Shape / kiểu | Nội dung |
|---|---|---|
| `ego_history_xyz`, `ego_history_rot`, `ego_history_tvals` | (16, 3), (16, 3, 3), (16,) | Như mẫu B |
| `ego_future_xyz`, `ego_future_rot`, `ego_future_tvals` | (64, 3), (64, 3, 3), (64,) | Như mẫu B |
| `action` | (64, 2) float32 | Cột 0: gia tốc (m/s²), cột 1: độ cong (1/m). `traj_to_action` với mean 0, std 1 (chưa chuẩn hoá) |
| `absolute_timestamps`, `relative_timestamps` | (8, 4) | Như mẫu B |
| `image_frame_idx` | (8, 4) int64 | Chỉ số dòng trong `camera/<CAM>.timestamps.parquet` |

`samples/<t0_us>.json`:

| Khoá | Nội dung |
|---|---|
| `clip_id`, `t0_us`, `camera_tmin`, `ego_t0_relative`, `ego_t0_frame_idx`, `camera_names` | Như mẫu B |
| `image_files` | 8 × 4 đường dẫn JPG tương đối với `source_dir` |
| `source_dir` | Thư mục clip thô (từ `meta.json`) |
| `cot` | Câu CoC |
| `keyframe` | `sources`, `clamped_from_us` |
| `validation` | `{"stage1": {...điểm}, "stage2": {...}, "stage3": {...}}`, lượt nào lỗi thì `null` |
| `label` | `yaml_path`, `model`, `reasoning_effort`, `coc_prompt_version` |
| `action_space` | `{"name": "unicycle_accel_curvature", "dt": 0.1, "normalized": false, "source": "alpamayo2@5977692"}` |

## API Design

```python
# tagdrive.coc.openai_client
@dataclass
class Image:            # một ảnh gửi đi: bytes JPG gốc, không encode lại
    data: bytes
    detail: str = "high"
    ref: str = ""       # tên file + ts, chỉ để log

Message = dict          # {"role": "system" | "user", "content": list[str | Image]}

@dataclass
class Usage:
    input_tokens: int; cached_input_tokens: int; output_tokens: int; reasoning_tokens: int
    cost_usd: float | None

@dataclass
class CallResult:
    parsed: BaseModel; usage: Usage; response_id: str; model: str; seconds: float

class IncompleteResponse(RuntimeError): ...   # status == "incomplete", có .reason
class Refusal(RuntimeError): ...              # model từ chối, có .text

def to_responses_input(messages: list[Message]) -> list[dict]: ...
def estimate_image_tokens(width: int, height: int, detail: str = "high") -> int: ...

class ResponsesClient:
    def __init__(self, model="gpt-6.1-terra", reasoning_effort="medium", max_output_tokens=25_000,
                 prices: dict | None = None, max_retries=5, timeout_s=600, client=None): ...
    def parse(self, messages: list[Message], schema: type[BaseModel]) -> CallResult: ...  # gọi responses.create

# tagdrive.coc.keyframes
@dataclass
class Keyframe:
    t_us: int; sources: list[dict]; clamped_from_us: int | None = None; status: str = "ok"

def ego_10hz(clip: PreparedClip) -> EgoMotion: ...            # egomotion prep trên cửa sổ camera
def meta_action_keyframes(tags, lo_us, hi_us, min_duration_s=1.0) -> list[Keyframe]: ...
def cut_in_keyframes(tags, lo_us, hi_us) -> list[Keyframe]: ...
def select_keyframes(clip: PreparedClip, cut_in_tags: list[Tag]) -> list[Keyframe]: ...

# tagdrive.coc.vlm_input
REL_S = np.arange(-2.0, 6.0, 0.5)                               # 16 mốc như repo
def frame_times(clip, camera, t_us, rel_s) -> np.ndarray: ...   # frame mới nhất không sau mốc
def meta_action_text(tags, t_s, rel_s) -> str: ...
def ego_speed_text(ego: EgoMotion, t_s, rel_s) -> str: ...
def coc_messages(clip, kf, meta_tags, ego) -> tuple[list[Message], list[int]]: ...

# tagdrive.coc.label / validate / sample
def label_keyframe(client, clip, kf, meta_tags, ego) -> dict: ...         # dict YAML
def validate_keyframe(client, clip, kf, coc: str, yaml_path) -> dict[int, dict]: ...
def build_c_sample(clip, kf, record: dict, evals: dict) -> tuple[dict, dict]: ...  # (mảng, json)

# tagdrive.coc.pipeline
def run_clip(clip_dir, out_dir, cut_in_tags_path, client, *, dry_run=False, only_us=None) -> RunSummary: ...
```

CLI:

```
python scripts/run_coc_pipeline.py data/processed/<clip> \
    --cut-in-tags outputs/cut_in/<clip>/tags.jsonl --out data/coc/terra-medium \
    [--model gpt-6.1-terra] [--effort medium] [--max-output-tokens 25000] \
    [--only 2.0] [--dry-run]
```

`--only` chỉ chạy keyframe có mốc đó (giây), để thử keyframe cut-in trước.

## Component Breakdown

| Module | Việc |
|---|---|
| `coc/prompts/coc.py` | Copy nguyên văn `coc_labeling/prompts/vlm/coc.py` (`system`, `images_prompt`, `meta_action_prompt`, `ego_state_prompt`, `output_prompts`, `PROMPT_VERSION`). Đầu file ghi nguồn `alpamayo-coc-autolabeler@4dda809`, Apache-2.0. Bên train sửa ở đây |
| `coc/prompts/validation.py` | Copy nguyên văn prompt + `EVAL_KEYS` của 3 file `eval_stage*_vllm.py` |
| `coc/schemas.py` | Pydantic: `CoCOutput` (khuôn `OutputSchema` của repo), `Stage1Eval`, `Stage2Eval`, `Stage3Eval` (trường theo `EVAL_KEYS`) |
| `coc/openai_client.py` | Client Responses API cho dòng GPT-6, xem mục dưới |
| `coc/keyframes.py` | Chọn và gộp keyframe, kiểm tra cửa sổ |
| `coc/vlm_input.py` | Chọn frame, đọc bytes JPG, text meta-action và tốc độ (chuyển từ `experiments/coc_vf_probe.py`, đổi sang egomotion prep), dựng 8 tin nhắn |
| `coc/label.py` | Gọi CoC, dựng dict YAML |
| `coc/validate.py` | 3 lượt, mỗi lượt 1 tin nhắn user: prompt text rồi ảnh (như `build_user_content`) |
| `coc/sample.py` | Mẫu B không ảnh + `traj_to_action` + ghép CoC và điểm |
| `coc/pipeline.py` | Điều phối, bỏ qua phần đã có, ghi `usage.jsonl`, `run.yaml` |
| `configs/coc.yaml` | Model, effort, `max_output_tokens`, bảng giá theo model, cửa sổ (2 s / 6 s / 2 Hz), camera `CAM_P_F` |
| `scripts/run_coc_pipeline.py` | CLI |
| `prep/sample.py` (sửa nhỏ) | `sample(..., with_images=True)`; luôn trả thêm `image_frame_idx`, `image_files`; `with_images=False` thì bỏ `image_frames` |
| `docs/training_handoff.md` | Tài liệu bàn giao |

### Client OpenAI (`coc/openai_client.py`)

Request gửi đi cho mỗi lượt:

```python
client.responses.create(
    model=self.model,
    input=to_responses_input(messages),
    text={"format": type_to_text_format_param(schema)},  # schema strict, giống hệt responses.parse gửi
    reasoning={"effort": self.reasoning_effort},
    max_output_tokens=self.max_output_tokens,  # gồm cả token suy luận
    store=False,
)
```

- `to_responses_input`: chuỗi -> `{"type": "input_text", "text": ...}`; `Image` -> `{"type": "input_image", "image_url": "data:image/jpeg;base64,...", "detail": "high"}`. Thứ tự tin nhắn và vai trò giữ nguyên như repo (tin `system` đầu tiên, các tin `user` sau).
- Không gửi `temperature`, `seed`, `top_p`: model suy luận không nhận các tham số này.
- Sau khi nhận:
  - `status == "incomplete"` -> `IncompleteResponse(reason)`; gợi ý tăng `max_output_tokens` hoặc giảm effort. Không thử lại tự động (chạy lại sẽ tốn tiền như cũ).
  - Có mục nội dung `type == "refusal"` -> `Refusal`.
  - Parse `output_text` bằng `schema.model_validate_json`; sai khuôn -> `ParseError`, giữ text để xem.
- Vì sao không dùng `responses.parse`: SDK parse JSON ngay khi nhận, nên câu trả lời bị cắt (`incomplete`) làm SDK ném lỗi validation, mất `status` và usage. Mọi lỗi (`IncompleteResponse`, `Refusal`, `ParseError`, `ResponseFailed`) mang theo `usage` và `response_id` để vẫn ghi được tiền đã tốn.
- Thử lại: dùng `max_retries` của SDK `openai` (tự thử lại 408/409/429/5xx và lỗi kết nối, có backoff). `timeout_s` 600 vì 16 ảnh + suy luận có thể lâu.
- Usage: `usage.input_tokens`, `input_tokens_details.cached_tokens`, `output_tokens`, `output_tokens_details.reasoning_tokens`. Chi phí = token × giá trong `configs/coc.yaml`; model không có giá thì `cost_usd = None`.
- API key: SDK tự đọc `OPENAI_API_KEY`; thiếu thì báo lỗi trước khi gọi. Không in, không ghi key. CLI gọi `load_env_file()` nạp `tagdrive/.env` (git-ignored) trước khi tạo client, `override=False`; thư viện và test không tự nạp `.env` để test không bao giờ dùng key thật.
- `estimate_image_tokens`: số ô 32 px, tối đa 2500 ô với `detail: high` (ảnh lớn hơn thu nhỏ giữ tỷ lệ), nhân hệ số 1.2 (giả định A3). 1920×1536 ≈ 3000 token. Chỉ dùng cho `--dry-run`; chi phí thật lấy từ usage.

### Chọn keyframe (`coc/keyframes.py`)

1. Egomotion 10 Hz: nội suy `egomotion.parquet` lên lưới 0, 0.1, … s trong cửa sổ camera `CAM_P_F` (repo chạy meta-action trên đúng đoạn clip). `heading` = yaw của trục x xe trong ENU, `speed` = độ lớn `(vx, vy)`.
2. Meta-action: `run_meta_action` -> mỗi đoạn (cả dọc lẫn ngang, mọi loại kể cả `maintain_speed`, `go_straight`, như mặc định repo) dài ≥ 1.0 s cho một keyframe tại mốc bắt đầu đoạn.
3. Cut-in: mỗi tag `cut_in` cho một keyframe tại `start_s`.
4. Cửa sổ: `lo = t_first + 2.0 s`, `hi = t_last − 6.0 s` theo frame `CAM_P_F`. Meta-action ngoài `[lo, hi]` bị bỏ (như lọc `min_start_ts`/`max_start_ts` của repo, nhưng tính theo độ dài clip thật thay vì cố định 13.5 s). Cut-in sớm hơn `lo` thì dời về `lo`, ghi `clamped_from_us`; muộn hơn `hi` thì bỏ.
5. Gộp: hai keyframe cách nhau < 50 ms thành một, nối `sources`. Không gộp các keyframe gần nhau hơn thế (repo cũng giữ hết).
6. Kiểm tra: `PreparedClip.check(t_us, 8 camera)` (mẫu B hợp lệ), và mỗi mốc trong 16 mốc ảnh có frame `CAM_P_F` cũ hơn mốc không quá 0.1 s. Hỏng thì `status` ghi lý do, không gọi API.
   - Không dùng luật "cửa sổ 8 s không chạm `camera_gap`": clip 28/02 mất lẻ 1 frame ở 4 chỗ của `CAM_P_F` (khoảng hở ≤ 69 ms), luật đó loại mọi keyframe; ở 2 Hz, mất 1 frame chỉ làm ảnh chọn được cũ thêm ≤ 33 ms.

### Text meta-action và tốc độ (đối chiếu code repo, 2026-11-19)

- Meta-action: 16 dòng `(t=±x.xs) longitudinal: …, lateral: …, lane: …` như `MetaActionLoader.process_meta_action` (`add_ts_prefix: true`). Repo **không đưa meta-action ngang** vào prompt (dòng gán `Lateral` bị comment, ghi chú "currently we do not feed this signal into VLM"), nên cột lateral luôn `Not Available`; config `feed_lateral_meta_action` (mặc định trong code `false` như repo). **User chọn bật** (2026-11-19, `configs/coc.yaml`: `true`): VF không có nhóm làn nên không bật thì VLM không có gợi ý ngang nào; rủi ro là VLM đọc "Steer Right" (từ độ cong) thành chuyển làn/nudge. Lane: `Not Available` (không có HD map). Probe cũ (`coc_vf_probe.py`) đưa cả lateral: khác repo.
- Tốc độ: **17 mốc** như `VectorLoader.convert_speed_to_text` (lịch sử −2.0 … 0.0 s gồm cả mốc hiện tại, tương lai +0.5 … +6.0 s), không phải 16 mốc ảnh như probe cũ. Tính từ vận tốc ENU của egomotion chiếu lên hướng xe.
- Dấu tốc độ ngang: theo câu trong prompt ("positive = rightward"). Đọc `trajdata.py` thì phép đổi trục của repo có vẻ cho dương = sang **trái**, ngược với câu đó; tagdrive làm theo câu chữ VLM đọc. Ego của 2 clip gần như không có tốc độ ngang nên ảnh hưởng nhỏ.

### Thời điểm ảnh

- CoC: 16 mốc `kf + [−2.0, −1.5, …, +5.5]` s, mỗi mốc lấy frame `CAM_P_F` mới nhất không sau mốc (cùng quy tắc với loader B).
- Kiểm tra dùng lại đúng các frame đó: lượt 1 = 4 frame đầu, lượt 2 = 12 frame sau, lượt 3 = cả 16. Repo cắt mp4 rồi lấy 2 fps bằng ffmpeg; trên JPG thì chọn thẳng theo thời điểm, cùng lưới 0.5 s.

### Gia tốc và độ cong (`coc/sample.py`)

```python
from alpamayo2_super.action_space.unicycle_accel_curvature import UnicycleAccelCurvatureActionSpace
space = UnicycleAccelCurvatureActionSpace()            # dt 0.1, 64 điểm, mean 0, std 1
action = space.traj_to_action(hist_xyz[None], hist_rot[None], fut_xyz[None], fut_rot[None])[0]
```

Đầu vào là quỹ đạo hệ xe tại t0 của mẫu B (float32 tensor). Hàm tự ước lượng vận tốc tại t0 từ quá khứ.

## Design Decisions

| Quyết định | Lý do | Phương án đã loại |
|---|---|---|
| Client viết mới, Responses API + `responses.create` với schema strict | Tài liệu OpenAI khuyên dùng Responses cho model suy luận; wrapper của repo chỉ nhận `gpt-5*`, gửi `max_tokens`/`temperature` mà model GPT-6 không nhận | Sửa wrapper `cloud.py` của repo (repo chỉ đọc); Chat Completions |
| Gửi bytes JPG gốc | Không encode lại, ảnh đúng như camera ghi | Đọc bằng OpenCV rồi encode lại (mất chất lượng, tốn CPU) |
| Prompt copy vào tagdrive | Bên train sửa theo data thật (user, 2026-11-18) | Import từ repo |
| `traj_to_action` import từ `alpamayo2_super` | Trùng đúng phép đổi ngược `action_to_traj` model dùng lúc inference | Copy code (dễ lệch khi NVIDIA sửa) |
| Không chuẩn hoá gia tốc/độ cong | Bộ số chuẩn hoá nằm trong config checkpoint, repo không có | Đoán mean/std |
| Mẫu C chỉ giữ chỉ mục ảnh | ~280 MB/mẫu nếu chép ảnh | npz có ảnh |
| `CutInTagger` chạy ngoài pipeline | Cần GPU + YOLO, đã có CLI; pipeline chỉ cần tag | Gọi tagger trong pipeline |
| Không tự thử lại khi `incomplete` | Thử lại tốn tiền như cũ, nên để người chỉnh `max_output_tokens`/effort | Tự tăng gấp đôi token như script kiểm tra của repo |
| Bỏ qua phần đã có khi chạy lại | Không trả tiền hai lần | Ghi đè |
| Meta-action trên đoạn camera, không dùng cả 60 s NAV | Giống repo (chạy trên clip); keyframe vẫn so được với kết quả cũ (5.7, 6.55, 6.7, 10.5 s) | Chạy trên cả NAV |

## Non-Functional Requirements

- Chi phí: cả 2 clip dưới $2 với `gpt-6.1-terra` effort `medium` (~$0.19/keyframe ước tính). `--dry-run` in ước tính trước.
- Tái lập: `run.yaml` ghi model, effort, `max_output_tokens`, `coc_prompt_version`, nguồn prompt, commit tagdrive; YAML ghi `response_id`. Model suy luận không cố định được kết quả (không có `seed`), nên chạy lại có thể ra câu khác: đây là lý do không ghi đè.
- An toàn data: chỉ gửi ảnh `CAM_P_F` và text prompt; `store=False`; đầu ra dưới `VF/data/coc/` (ngoài git); key chỉ từ biến môi trường.
- Test không gọi mạng: client nhận `client=` giả (có `.responses.create`), mọi test dùng client giả.
