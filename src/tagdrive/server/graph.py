"""Pipeline description the UI graph is generated from. Not editable from the web.

The nodes and groups follow the vault canvas `06 - Canvas/Alpamayo/Alpamayo.canvas`. Process steps are numbered
like the top-level `N. ` lines of the node's note (tests check this);
steps the note does not have are marked `added`. Each step says what goes in, what it does, what comes
out and which step / node uses the result (`feeds`: "node" or "node.step"). `view` names the picture
the UI draws for it on the selected clip.

An input / output may name a quick view (`Io.ref`, one of PREVIEWS): clicking it in the UI opens a card
with that item's data at the cursor. `how` is the detailed method behind "Làm gì": sub-steps, the
parameters (values read at request time from what the clip / run actually used, see how.py) and code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

CANVAS = "06 - Canvas/Alpamayo"  # the graph follows Alpamayo.canvas; each node opens its note
DEPRECATED = "04 - Notes/Dataset - deprecated"

# quick views the UI knows how to draw (web/src/pipeline/Preview.tsx)
PREVIEWS = frozenset({
    "frames", "cameras", "front", "calibration", "meta", "nav", "vehicle_info", "egomotion", "quality", "lidar",
    "tracks", "tags", "meta_action", "keyframes", "prompt", "coc", "validation", "review",
    "t0s", "sample_b", "sample_images", "labels", "sample_kf", "sample_c",
})


@dataclass(frozen=True)
class Io:
    text: str
    ref: str | None = None


@dataclass(frozen=True)
class Param:
    name: str
    source: str  # "prep.<key>" (meta.json config), "cut_in.<key>" (tracker run.yaml), "coc.<key>", "=<code constant>"
    desc: str


@dataclass(frozen=True)
class How:
    steps: tuple[str, ...]
    params: tuple[Param, ...] = ()
    code: tuple[str, ...] = ()


def _io(items) -> tuple[Io, ...]:
    return tuple(x if isinstance(x, Io) else Io(x) for x in items)


@dataclass(frozen=True)
class Step:
    no: str
    name: str
    does: str
    inputs: tuple[Io, ...]
    outputs: tuple[Io, ...]
    feeds: tuple[str, ...] = ()
    view: str | None = None
    todo: bool = False  # not done in tagdrive (drawn dashed)
    added: bool = False  # tagdrive step the vault note does not number
    how: How | None = None

    def __post_init__(self):
        object.__setattr__(self, "inputs", _io(self.inputs))
        object.__setattr__(self, "outputs", _io(self.outputs))


@dataclass(frozen=True)
class Node:
    id: str
    kind: str  # data | process | todo
    label: str
    what: str
    pos: tuple[float, float]  # canvas groups laid out left to right (preprocessing, phases, split, training)
    note: str | None = None  # path inside the vault
    view: str | None = None  # picture of a data node
    steps: tuple[Step, ...] = ()
    ext_in: str | None = None  # source outside the graph
    ext_out: str | None = None  # consumer outside the graph
    group: str | None = None  # canvas group drawn behind the node (GROUPS)


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    todo: bool = False


def _note(path: str) -> str:
    """A note of the canvas folder, `path` relative to it without .md."""
    return f"{CANVAS}/{path}.md"


PREP = (
    Step("1", "Trục thời gian và chỉ mục ảnh",
        "Lấy frame sớm nhất trong 8 camera làm mốc 0 s, mọi thời điểm tính bằng µs; mỗi camera một bảng (frame, "
        "thời điểm, tên file), không chép ảnh.",
        inputs=(
            Io("tên file JPG `<giây>-<nano giây>` của 8 camera", "frames"),
            Io("thư mục CAMERA/<camera>", "cameras"),
        ),
        outputs=(Io("meta.json: mốc 0, độ dài clip", "meta"), Io("camera/<camera>.timestamps.parquet", "frames")),
        feeds=("prep.3", "prep.4", "sampling.5", "kf_select.3", "coc_label.1"), view="sensors",
        how=How(
            steps=(
                "Đọc tên mọi file ảnh của từng camera CAM_P_*; tên `<giây>-<nano giây>.jpg` là lúc chụp theo đồng "
                "hồ máy ghi (epoch).",
                "Lấy thời điểm nhỏ nhất trong 8 camera làm mốc 0 (`t_origin_epoch_ns` trong meta.json).",
                "Mọi thời điểm khác (ảnh, NAV, CSV) đổi về µs tính từ mốc này; dữ liệu ghi trước mốc có t âm.",
                "Độ dài clip = frame cuối muộn nhất trong các camera.",
                "Với mỗi camera, sắp các file ảnh theo thời điểm trong tên.",
                "Ghi mỗi frame một dòng: `frame_idx`, `t_us` (trên trục clip), `src_name` (tên file gốc).",
                "Không chép, không nén ảnh: bước sau mở thẳng file JPG gốc qua `src_name` (meta.json ghi thư mục "
                "gốc).",
            ),
            params=(Param("Camera", "=CAM_P_* (8 camera thường)", "camera mắt cá CAM_F_* bỏ qua"),),
            code=(
                "src/tagdrive/prep/convert.py: _write_clip",
                "src/tagdrive/data/frames.py: stamped_images",
                "src/tagdrive/prep/convert.py: index_camera",
            ),
        ),
    ),
    Step("2", "Calibration",
        "Chọn bộ thông số có hiệu lực vào ngày của clip, gom vào một file.",
        inputs=(Io("Calibration_params/*.json"),),
        outputs=(Io("calibration.json", "calibration"),),
        feeds=("prep.3", "kf_select.3"), view="lidar",
        how=How(
            steps=(
                "Đọc `*_Extrinsics_By_Dates.json`, chọn giai đoạn có valid_from ≤ ngày của clip < valid_to (ngày "
                "lấy từ tên thư mục clip).",
                "Đọc `*_Intrinsics.json`: ma trận camera (tiêu cự, tâm ảnh) và hệ số méo của từng camera.",
                "Gom vào calibration.json kèm quy ước: hệ xe x trước, y trái, z lên (mét); extrinsic camera là xe →"
                " camera (trục OpenCV); LiDAR, IMU, NAV là cảm biến → xe.",
                "`sensor_offset_ms` chép nguyên, chưa áp vào thời gian (chưa rõ dấu).",
            ),
            params=(),
            code=("src/tagdrive/data/calib.py: load_calibration_period",),
        ),
    ),
    Step("3", "Egomotion",
        "GPSTime đổi sang UTC; lat/lon đổi sang mét (ENU, gốc tại điểm NAV đầu); góc đổi sang phép quay 3D; dời về "
        "gốc xe bằng extrinsic NAV.",
        inputs=(
            Io("CSV NAV ~100 Hz: GPSTime, lat/lon/alt, heading/pitch/roll, vận tốc, độ lệch chuẩn", "nav"),
            Io("calibration.json", "calibration"),
        ),
        outputs=(Io("egomotion.parquet: vị trí, hướng, vận tốc của xe theo thời gian", "egomotion"),),
        feeds=("prep.4", "sampling.4", "kf_select.1"), view="trajectory",
        how=How(
            steps=(
                "Đọc 15 cột của NAV (tô vàng trong bảng NAV ở dưới).",
                "Thời gian: GPSWeek + GPSTime đổi ra UTC (trừ giây nhuận), rồi cộng độ lệch trung vị giữa đồng hồ "
                "máy ghi và UTC để NAV cùng đồng hồ với camera. Cột Timestamp rung ~10 ms nên không dùng trực tiếp.",
                "Vị trí: lat/lon/alt → toạ độ ECEF → ENU (mét theo hướng đông, bắc, lên), gốc tại dòng NAV đầu.",
                "Hướng: Heading/Pitch/Roll → phép quay 3D (thứ tự z, x, y; heading 0 = bắc, theo chiều kim đồng "
                "hồ).",
                "Dời từ chỗ gắn NAV về gốc xe bằng extrinsic NAV trong calibration.json.",
                "Vận tốc lấy thẳng Ve/Vn/Vu; pos_std = max(Latitude_std, Longitude_std); heading_std giữ nguyên.",
            ),
            params=(
                Param("Giây nhuận GPS", "=18 s", "GPS chạy trước UTC 18 s (không đổi từ 2017)"),
                Param("Hình Trái Đất", "=WGS84", "dùng để đổi lat/lon sang mét"),
            ),
            code=(
                "src/tagdrive/prep/egomotion.py: load_nav_egomotion",
                "src/tagdrive/prep/egomotion.py: nav_time_ns",
                "src/tagdrive/prep/egomotion.py: geodetic_to_enu, nav_attitude, apply_mount",
            ),
        ),
    ),
    Step("4", "Kiểm tra chất lượng",
        "Đánh dấu khoảng mất frame, định vị kém, tốc độ lệch giữa NAV và xe.",
        inputs=(Io("chỉ mục ảnh", "frames"), Io("egomotion", "egomotion"), Io("CSV VEHICLE_INFO", "vehicle_info")),
        outputs=(Io("quality.json: các đoạn lỗi", "quality"),),
        feeds=("sampling.3", "kf_select.6"), view="quality",
        how=How(
            steps=(
                "Mất frame: khoảng giữa 2 frame liền nhau của một camera lớn hơn hệ số × khoảng trung vị của camera"
                " đó.",
                "Định vị kém: pos_std hoặc heading_std của egomotion vượt ngưỡng.",
                "Tốc độ lệch: tốc độ tính từ vị trí egomotion (mỗi 0.1 s) lệch tốc độ xe báo (VEHICLE_INFO, km/h → "
                "m/s) quá ngưỡng, kéo dài ít nhất thời gian tối thiểu.",
                "Ghi các đoạn vào quality.json. Mẫu lái và keyframe có cửa sổ chạm đoạn lỗi sẽ bị loại; mất frame "
                "chỉ tính cho camera mẫu đó dùng.",
            ),
            params=(
                Param("Hệ số mất frame", "prep.camera_gap_factor", "× khoảng trung vị giữa 2 frame"),
                Param("Lệch chuẩn vị trí tối đa", "prep.pos_std_max_m", "mét"),
                Param("Lệch chuẩn hướng tối đa", "prep.heading_std_max_deg", "độ"),
                Param("Lệch tốc độ tối đa", "prep.speed_diff_max_mps", "m/s"),
                Param("Lệch tốc độ kéo dài tối thiểu", "prep.speed_mismatch_min_s", "giây"),
            ),
            code=("src/tagdrive/prep/quality.py: camera_gaps, nav_poor, speed_mismatch",),
        ),
    ),
)

SAMPLING = (
    Step("1", "Liệt kê t0",
        "Quét cả clip, 10 mốc mỗi giây.",
        inputs=(Io("trục thời gian của clip"),),
        outputs=(Io("các t0 ứng viên", "t0s"),),
        feeds=("sampling.2",), view="valid_t0",
        how=How(
            steps=(
                "Lấy t0 cách nhau 0.1 s, từ 0 tới hết clip (theo độ dài trong meta.json).",
                "Mỗi t0 là một mẫu lái tiềm năng: lúc đó xe đã thấy gì (4 ảnh ngay trước) và sẽ đi đâu (quỹ đạo "
                "sau).",
            ),
            params=(Param("Khoảng giữa 2 t0", "=0.1 s", "10 mốc mỗi giây"),),
            code=("src/tagdrive/prep/sample.py: PreparedClip.valid_t0s", "src/tagdrive/server/samples.py: t0s"),
        ),
    ),
    Step("2", "Tính các mốc",
        "16 mốc quá khứ, 64 mốc tương lai cách nhau 0.1 s, 4 mốc ảnh.",
        inputs=(Io("t0"),),
        outputs=(Io("80 mốc quỹ đạo", "sample_b"), Io("4 mốc ảnh", "sample_images")),
        feeds=("sampling.3", "sampling.4", "sampling.5"), view="sample_times",
        how=How(
            steps=(
                "Quá khứ: 16 mốc t0 − 1.5 s … t0, cách 0.1 s (mốc cuối chính là t0).",
                "Tương lai: 64 mốc t0 + 0.1 s … t0 + 6.4 s.",
                "Ảnh: 4 mốc t0 − 0.3 s … t0 cho mỗi camera.",
            ),
            params=(Param("Khoảng giữa 2 mốc", "=0.1 s", "giống loader của Alpamayo"),),
            code=("src/tagdrive/prep/sample.py: PreparedClip._times",),
        ),
    ),
    Step("3", "Kiểm tra t0",
        "Giữ t0 có đủ quỹ đạo từ t0 − 1.5 s tới t0 + 6.4 s, đủ 4 ảnh từ t0 − 0.3 s, và không chạm đoạn lỗi.",
        inputs=(
            Io("t0 ứng viên", "t0s"),
            Io("egomotion", "egomotion"),
            Io("chỉ mục ảnh", "frames"),
            Io("quality.json", "quality"),
        ),
        outputs=(Io("các t0 hợp lệ", "t0s"),),
        feeds=("sampling.4", "sampling.5"), view="valid_t0",
        how=How(
            steps=(
                "Quỹ đạo: cả cửa sổ t0 − 1.5 s tới t0 + 6.4 s phải nằm trong egomotion, nếu không thì loại (lý do: "
                "ngoài quỹ đạo).",
                "Ảnh: t0 − 0.3 s tới t0 phải nằm trong khoảng ghi của mọi camera mẫu dùng, nếu không thì loại (lý "
                "do: ngoài ảnh camera).",
                "Đoạn định vị kém hoặc tốc độ lệch chạm cửa sổ quỹ đạo thì loại.",
                "Đoạn mất frame chạm cửa sổ ảnh thì loại; chỉ tính camera mẫu dùng.",
            ),
            params=(
                Param("Quá khứ", "=16 mốc, 1.5 s", ""),
                Param("Tương lai", "=64 mốc, 6.4 s", ""),
                Param("Ảnh mỗi camera", "=4, cách 0.1 s", ""),
            ),
            code=("src/tagdrive/prep/sample.py: PreparedClip.check", "src/tagdrive/prep/quality.py: overlaps"),
        ),
    ),
    Step("4", "Nội suy và đổi toạ độ",
        "NAV không rơi đúng mốc: vị trí nội suy bằng spline, hướng bằng slerp; rồi đổi về hệ toạ độ của xe lúc t0 "
        "(x theo mũi xe, y sang trái).",
        inputs=(Io("egomotion ~100 Hz", "egomotion"), Io("80 mốc", "sample_b")),
        outputs=(Io("ego_history_xyz/rot", "sample_b"), Io("ego_future_xyz/rot", "sample_b")),
        feeds=("sampling.6", "sampling.7"), view="traj_b",
        how=How(
            steps=(
                "Egomotion có ~100 dòng mỗi giây nhưng thời điểm không trùng đúng các mốc 0.1 s.",
                "Vị trí: spline bậc ba (CubicSpline) qua các dòng egomotion, rồi đọc giá trị tại 80 mốc.",
                "Hướng: nội suy cầu (slerp) giữa hai phép quay gần nhất.",
                "Cách làm giống hàm interpolate của physical_ai_av, kể cả việc tính thời gian từ dòng egomotion "
                "đầu.",
                "Lấy vị trí và hướng của xe lúc t0 làm gốc.",
                "Mọi điểm khác: trừ vị trí lúc t0, rồi quay ngược theo hướng lúc t0: xyz_local = R0⁻¹ (xyz − xyz0).",
                "Hướng: rot_local = R0⁻¹ R, lưu thành ma trận 3 × 3.",
                "Kết quả: điểm quá khứ cuối là (0, 0, 0); quỹ đạo đi thẳng thì nằm dọc trục x.",
            ),
            params=(),
            code=(
                "src/tagdrive/prep/sample.py: PreparedClip.sample",
                "src/tagdrive/prep/egomotion.py: interpolate",
                "src/tagdrive/prep/sample.py: to_t0_frame",
            ),
        ),
    ),
    Step("5", "Lấy ảnh",
        "Mỗi camera, mỗi mốc ảnh: frame gần nhất tại hoặc trước mốc; ghi thời điểm thật của từng ảnh.",
        inputs=(Io("chỉ mục ảnh 8 camera", "frames"),),
        outputs=(
            Io("8 × 4 ảnh", "sample_images"),
            Io("absolute / relative_timestamps", "sample_images"),
            Io("camera_tmin", "sample_b"),
            Io("ego_t0_relative", "sample_b"),
        ),
        feeds=("sampling.8", "sampling.9"), view="sample_b_images",
        how=How(
            steps=(
                "Với mỗi camera và mỗi mốc ảnh, lấy frame mới nhất có thời điểm không sau mốc, như VideoReader của "
                "physical_ai_av chọn frame.",
                "Đọc file JPG gốc qua chỉ mục ảnh; không dùng video nén.",
                "absolute_timestamps: thời điểm thật của từng ảnh đã chọn (µs trên trục clip), khác mốc vài chục "
                "ms.",
                "camera_tmin: ảnh sớm nhất trong tất cả ảnh đã chọn.",
                "relative_timestamps: giây tính từ camera_tmin; ego_t0_relative: t0 tính từ camera_tmin.",
            ),
            params=(),
            code=(
                "src/tagdrive/prep/sample.py: PreparedClip.sample, read_image",
                "src/tagdrive/prep/sample.py: PreparedClip.sample",
            ),
        ),
    ),
    Step("6", "Mã hoá quỹ đạo quá khứ",
        "16 điểm quá khứ thành 15 bước dịch (dx, dy, dz), mỗi thành phần chia vào 1 trong 1 000 ô: 45 token.",
        inputs=(Io("ego_history_xyz", "sample_b"),),
        outputs=(Io("history_tokens: 45 số 0–999"),),
        feeds=("sampling.8", "sampling.9"), view=None,
        how=How(
            steps=(
                "Trừ hai điểm liên tiếp: 16 điểm cho 15 bước dịch (dx, dy, dz), mỗi bước là quãng xe đi trong 0.1 "
                "s.",
                "dx, dy chia trong [−4, 4] m, dz trong [−10, 10] m, mỗi khoảng 1 000 ô: ô = round((d − min) / (max "
                "− min) × 999).",
                "Thông số lấy từ config.json của nvidia/Alpamayo2-Super (DeltaTrajectoryTokenizer, không đệm gốc ở "
                "đầu).",
            ),
            params=(Param("Số ô", "=1 000", "mỗi thành phần"), Param("Số token", "=45", "15 bước × 3")),
            code=("src/tagdrive/train/tokens.py: TrajTokenizer.encode_history",),
        ),
    ),
    Step("7", "Action và token tương lai",
        "64 điểm tương lai đổi thành 64 × (gia tốc, độ cong), chuẩn hoá theo số liệu của NVIDIA, chia [−10, 10] "
        "thành 3 000 ô: 128 token.",
        inputs=(Io("ego_history / ego_future xyz, rot", "sample_b"),),
        outputs=(Io("action (64 × 2)", "sample_b"), Io("future_tokens: 128 số 0–2999")),
        feeds=("sampling.8", "sampling.9"), view=None,
        how=How(
            steps=(
                "`traj_to_action` của alpamayo2 (Unicycle, mục 3.2.2 của paper) đổi 64 điểm tương lai, kèm quá khứ "
                "để lấy vận tốc đầu, thành 64 cặp (gia tốc m/s², độ cong 1/m); chỉ xét mặt phẳng, bỏ trục z.",
                "Chuẩn hoá z-score theo mean / std trong config.json, rồi chia đều [−10, 10] thành 3 000 ô.",
                "128 token xếp xen kẽ (gia tốc, độ cong). Giải mã ngược để kiểm tra: lệch quỹ đạo thật vài cm trên "
                "mặt đường.",
            ),
            params=(Param("Số ô", "=3 000", ""), Param("Số token", "=128", "64 × 2")),
            code=(
                "src/tagdrive/train/tokens.py: TrajTokenizer.encode_future, decode_future",
                "src/tagdrive/coc/sample.py: traj_actions",
            ),
        ),
    ),
    Step("8", "Dựng hội thoại",
        "messages theo build_conversation của alpamayo2: system, user (ảnh 8 camera, 45 ô chờ quá khứ, câu lệnh), "
        "assistant (128 ô chờ tương lai).",
        inputs=(Io("đường dẫn ảnh", "sample_images"),),
        outputs=(Io("messages"),),
        feeds=("sampling.9",), view=None,
        how=How(
            steps=(
                "system: \"You are a driving assistant that generates safe and accurate actions.\"",
                "user: với từng camera ghi tên camera, rồi \"frame 0\" + ảnh … \"frame 3\" + ảnh; sau đó 45 ô chờ token"
                " quá khứ; cuối cùng \"output the future trajectory.\"",
                "assistant: 128 ô chờ token tương lai. Lúc train, collate thay ô chờ bằng token thật và chỉ tính "
                "loss trên 128 token này (cùng 2 dấu mở / đóng).",
            ),
            params=(),
            code=(
                "src/tagdrive/train/conversation.py: build_messages",
                "src/tagdrive/train/collate.py: Phase1Collator",
            ),
        ),
    ),
    Step("9", "Ghi ra data/samples/phase1",
        "Mỗi t0 hợp lệ một dòng samples.jsonl, mảng số thực ở arrays/, thông số chung ở dataset.json.",
        inputs=(Io("quỹ đạo", "sample_b"), Io("ảnh", "sample_images"), Io("token, messages")),
        outputs=(Io("mẫu B", "sample_b"),),
        feeds=("sample_b",), view="sample_keys",
        how=How(
            steps=(
                "Gom các mảng thành một dict có khoá giống load_physical_aiavdataset của alpamayo2, không có chiều "
                "batch.",
                "Thêm image_frame_idx và image_files (tagdrive thêm) để biết ảnh lấy từ file nào.",
                "Mẫu B không ghi ra đĩa: tạo khi cần từ clip chuẩn (bước B → C ghi mẫu tại keyframe).",
                "samples.jsonl: định danh, đường dẫn ảnh, token, messages, số kiểm (lệch khi giải mã ngược, số "
                "token chạm ô biên).",
                "arrays/<clip_id>/<t0_us>.npz: quỹ đạo số thực và action; dataset.json: tokenizer quỹ đạo, tên "
                "camera, thư mục ảnh gốc của mỗi clip.",
            ),
            params=(),
            code=(
                "src/tagdrive/prep/sample.py: PreparedClip.sample, load_sample",
                "src/tagdrive/train/export.py: export_phase1",
                "scripts/export_phase1.py",
            ),
        ),
    ),
)

KF_SELECT = (
    Step("1", "Meta-action của ego",
        "Cắt quỹ đạo thành đoạn khi gia tốc hoặc độ cong vượt ngưỡng, đặt tên từng đoạn, gộp đoạn quá ngắn.",
        inputs=(Io("egomotion 10 Hz: tốc độ, hướng xe", "egomotion"),),
        outputs=(
            Io("đoạn hành vi dọc (tăng / giảm / giữ tốc)", "meta_action"),
            Io("đoạn hành vi ngang (đi thẳng / đánh lái)", "meta_action"),
        ),
        feeds=("kf_select.2", "coc_label.1"), view="meta_action",
        how=How(
            steps=(
                "Lấy egomotion 10 Hz trên khoảng camera ghi: vị trí nội suy spline, hướng nội suy slerp, tốc độ từ "
                "vx, vy.",
                "Dọc: gia tốc = độ đổi tốc độ mỗi 0.1 s, làm mượt 5 mốc. Cắt đoạn mỗi khi gia tốc đi qua một ngưỡng"
                " (có vùng trễ 15% để không nhảy qua lại) hoặc tốc độ qua ±0.3 m/s.",
                "Ngang: độ đổi hướng trên mỗi mét đi được, làm mượt 5 mốc. Cắt đoạn mỗi khi đi qua một ngưỡng.",
                "Đặt tên đoạn theo giá trị trung bình trong đoạn. Dọc: tăng / giảm tốc nhẹ khi gia tốc TB 0.15–1.4 "
                "m/s² và tốc độ đổi ≥ 0.8 m/s, mạnh khi > 1.4 m/s², còn lại giữ tốc. Ngang: đánh lái khi ≥ 0.0015 "
                "rad/m và tổng đổi hướng ≥ 0.015 rad, gắt khi ≥ 0.05 rad/m và ≥ 0.2 rad, còn lại đi thẳng.",
                "Gộp đoạn quá ngắn vào đoạn bên cạnh.",
                "Kênh làn (chuyển làn) cần HD map nên bỏ qua.",
            ),
            params=(
                Param("Tần số", "=10 Hz", "repo giả định 0.1 s giữa 2 mốc"),
                Param("Ngưỡng cắt dọc", "=±0.1, ±1.25 m/s²", "gia tốc đã làm mượt"),
                Param("Ngưỡng cắt ngang", "=±0.001, ±0.05 rad/m", "độ đổi hướng trên mỗi mét"),
                Param("Đoạn dọc ngắn nhất", "=0.8 s (giữ tốc: 1.2 s)", "ngắn hơn thì gộp"),
                Param("Đoạn ngang ngắn nhất", "=1.0 s", "ngắn hơn thì gộp"),
            ),
            code=(
                "src/tagdrive/taggers/meta_action.py: run_meta_action",
                "third_party/alpamayo_coc/meta_action/processor/longitudinal, lateral",
                "third_party/alpamayo_coc/meta_action/cleaning.py",
            ),
        ),
    ),
    Step("2", "Ứng viên từ meta-action",
        "Mỗi đoạn meta-action dài từ 1 s cho một ứng viên ở đầu đoạn, lúc ego bắt đầu đổi hành vi.",
        inputs=(Io("đoạn meta-action", "meta_action"),),
        outputs=(Io("ứng viên keyframe", "keyframes"),),
        feeds=("kf_select.4",), view="keyframes",
        how=How(
            steps=(
                "Ứng viên: đầu mỗi đoạn meta-action dài ít nhất 1 s, cả dọc lẫn ngang (cách máy gán của paper, mục "
                "4.3.2).",
                "Đoạn ngắn hơn 1 s coi là nhiễu, bỏ (theo keyframe_auto_select của repo).",
            ),
            params=(Param("Đoạn ngắn nhất làm ứng viên", "=1.0 s", "giống keyframe_auto_select của repo"),),
            code=("src/tagdrive/coc/keyframes.py: meta_action_keyframes",),
        ),
    ),
    Step("3", "Ứng viên từ tag cut-in",
        "Ứng viên = mốc bắt đầu của mỗi tag cut-in (paper Tab. 3). Tag do CutInTagger tạo: YOLO + ByteTrack theo "
        "dõi ô tô, chân box chiếu xuống mặt đường, xe từ ngoài đi vào làn ego là cut-in.",
        inputs=(
            Io("ảnh CAM_P_F 30 Hz", "front"),
            Io("calibration.json", "calibration"),
            Io("LiDAR (độ cao mặt đường)", "lidar"),
        ),
        outputs=(
            Io("tracks.csv: từng xe theo thời gian", "tracks"),
            Io("tags.jsonl: tag cut-in (bắt đầu, kết thúc)", "tags"),
            Io("ứng viên keyframe", "keyframes"),
        ),
        feeds=("kf_select.4",), view="tracker",
        how=How(
            steps=(
                "YOLO tìm ô tô, xe buýt, xe tải trên từng ảnh CAM_P_F; ByteTrack nối các box qua frame thành từng "
                "xe có số hiệu. Xe máy chưa tính.",
                "Chân box (giữa cạnh dưới) chiếu xuống mặt đường bằng calibration, với độ cao mặt đường lấy từ "
                "LiDAR: ra khoảng cách phía trước và lệch ngang (mét). Box chạm mép dưới ảnh bị bỏ vì không thấy "
                "chỗ bánh chạm đất.",
                "Biên làn ego theo thời gian lấy từ vạch sơn trên ảnh nhìn từ trên xuống; không thấy vạch thì dùng "
                "± nửa bề rộng làn.",
                "Vị trí làm mượt (trung vị trượt). Với từng xe: ở phía trước nhưng ngoài làn đủ lâu, rồi nằm trong "
                "làn liên tục đủ lâu → một tag cut-in.",
                "Bắt đầu: lùi từ lúc vào làn chừng nào xe còn dịch về phía làn ego nhanh hơn ngưỡng (theo paper "
                "Alpamayo-R1, Tab. 3). Kết thúc: lúc cả hai góc dưới của box đã nằm trong làn.",
            ),
            params=(
                Param("Model", "cut_in.config.model", "YOLO dùng để tìm xe"),
                Param("Loại xe", "cut_in.config.classes", "chỉ tính các loại này"),
                Param("Độ tin cậy tối thiểu", "cut_in.config.conf", "box thấp hơn bị bỏ"),
                Param("Độ cao mặt đường", "cut_in.ground_z", "mét, trong hệ xe"),
                Param("Xa nhất", "cut_in.config.max_fwd_m", "mét phía trước; xa hơn chiếu xuống đường kém tin cậy"),
                Param("Nửa bề rộng làn", "cut_in.config.lane_half_width_m", "mét, dùng khi không thấy vạch sơn"),
                Param("Ở ngoài làn tối thiểu", "cut_in.config.min_out_s", "giây"),
                Param("Ở trong làn tối thiểu", "cut_in.config.min_in_s", "giây"),
                Param("Tốc độ dịch ngang để tính bắt đầu", "cut_in.config.start_lat_speed_mps", "m/s"),
                Param("Cửa sổ làm mượt", "cut_in.config.smooth_s", "giây"),
            ),
            code=(
                "src/tagdrive/taggers/cut_in.py: CutInTagger.track, _detect_track, _make_tag",
                "src/tagdrive/data/calib.py: image_to_ground",
                "src/tagdrive/lane.py: estimate_lane",
                "src/tagdrive/coc/keyframes.py: cut_in_keyframes",
            ),
        ),
    ),
    Step("4", "Lọc theo cửa sổ",
        "Giữ ứng viên có đủ 2 s ảnh camera trước phía trước và 6 s phía sau.",
        inputs=(Io("ứng viên keyframe", "keyframes"), Io("chỉ mục ảnh CAM_P_F", "frames")),
        outputs=(Io("ứng viên trong cửa sổ, hoặc outside_window", "keyframes"),),
        feeds=("kf_select.5",), view="keyframes",
        how=How(
            steps=(
                "Vùng hợp lệ: từ frame CAM_P_F đầu + 2 s tới frame cuối − 6 s, để đủ 16 ảnh của cửa sổ 8 s.",
                "Ứng viên ngoài vùng bị loại. Riêng cut-in bắt đầu trước vùng thì dời tới đầu vùng, vì lúc đó "
                "cut-in vẫn đang diễn ra.",
            ),
            params=(
                Param("Trước mốc", "coc.history_s", "giây ảnh cần có trước keyframe"),
                Param("Sau mốc", "coc.future_s", "giây ảnh cần có sau keyframe"),
                Param("Camera", "coc.camera", "camera VLM xem"),
            ),
            code=("src/tagdrive/coc/keyframes.py: window_us, select_keyframes",),
        ),
    ),
    Step("5", "Gộp ứng viên gần nhau",
        "Ứng viên cách ứng viên đầu nhóm dưới 0.5 s thì gộp, giữ mốc sớm nhất.",
        inputs=(Io("ứng viên trong cửa sổ", "keyframes"),),
        outputs=(Io("keyframe sau khi gộp", "keyframes"),),
        feeds=("kf_select.6",), view="keyframes",
        how=How(
            steps=("Gộp các mốc cách mốc đầu nhóm dưới ngưỡng gộp: giữ thời điểm đầu, nối các nguồn.",),
            params=(Param("Ngưỡng gộp", "coc.merge_keyframes_s", "giây"),),
            code=("src/tagdrive/coc/keyframes.py: merge_keyframes",),
        ),
    ),
    Step("6", "Kiểm tra keyframe",
        "Phải lấy được mẫu lái hợp lệ tại keyframe, và mỗi mốc 2 Hz có frame camera trước cũ không quá 0.1 s.",
        inputs=(Io("keyframe sau khi gộp", "keyframes"), Io("quality.json", "quality")),
        outputs=(Io("keyframes.json: mốc dùng / bị loại và lý do", "keyframes"),),
        feeds=("coc_label.1", "coc_sample.2"), view="keyframes",
        how=How(
            steps=(
                "Kiểm tra từng mốc: có mẫu lái hợp lệ tại đó (không chạm đoạn lỗi), và mỗi mốc 2 Hz có frame "
                "CAM_P_F cũ không quá 0.1 s.",
            ),
            params=(Param("Tuổi frame tối đa", "=0.1 s", "frame lấy cho mốc 2 Hz"),),
            code=("src/tagdrive/coc/keyframes.py: check_keyframe, select_keyframes",),
        ),
    ),
)

COC_LABEL = (
    Step("1", "Dựng đầu vào cho VLM",
        "16 ảnh 2 ảnh/giây (−2 s … +5.5 s); meta-action và tốc độ viết thành chữ, mỗi 0.5 s một dòng.",
        inputs=(
            Io("keyframe", "keyframes"),
            Io("ảnh CAM_P_F", "front"),
            Io("meta-action", "meta_action"),
            Io("tốc độ", "egomotion"),
        ),
        outputs=(Io("prompt: 8 tin nhắn, 16 ảnh", "prompt"),),
        feeds=("coc_label.2", "coc_label.3"), view="window16",
        how=How(
            steps=(
                "16 thời điểm quanh keyframe: −2.0 s … +5.5 s, cách nhau 0.5 s (2 ảnh mỗi giây).",
                "Mỗi thời điểm lấy frame CAM_P_F mới nhất không sau thời điểm đó, cũ không quá 0.1 s; gửi nguyên "
                "file JPG gốc với `detail: high`.",
                "Meta-action viết thành chữ, mỗi ảnh một dòng `(t=-2.0s) longitudinal: ..., lateral: ..., lane: "
                "...`. Lane luôn là Not Available vì không có HD map.",
                "Tốc độ viết thành chữ ở 17 mốc (−2.0 … +6.0 s), tách tốc độ dọc và tốc độ ngang (dương là sang "
                "phải).",
                "Ghép thành 8 tin nhắn theo thứ tự CoCAgent của repo: lời dặn hệ thống, giới thiệu ảnh, 16 ảnh, "
                "giới thiệu meta-action, các dòng meta-action, giới thiệu tốc độ, các dòng tốc độ, câu hỏi và mẫu "
                "đầu ra.",
            ),
            params=(
                Param("Camera", "run.camera", "camera VLM xem"),
                Param("Trước keyframe", "coc.history_s", "giây"),
                Param("Sau keyframe", "coc.future_s", "giây"),
                Param("Khoảng giữa 2 ảnh", "coc.step_s", "giây"),
                Param("Đưa hành vi ngang vào prompt", "run.feed_lateral_meta_action", "repo gốc không đưa"),
                Param("Độ phân giải ảnh", "coc.image_detail", "high: gửi ảnh gốc, không thu nhỏ"),
            ),
            code=(
                "src/tagdrive/coc/vlm_input.py: coc_messages, select_frames",
                "src/tagdrive/coc/vlm_input.py: meta_action_text, ego_speed_text",
                "src/tagdrive/coc/prompts/coc.py",
            ),
        ),
    ),
    Step("2", "Gọi VLM viết CoC",
        "VLM đọc prompt, trả structured CoC: quyết định lái (Tab. 1), critical components (Tab. 2) và câu CoC ghép "
        "từ hai phần đó.",
        inputs=(Io("prompt", "prompt"),),
        outputs=(Io("cot_<t>.yaml: quyết định, components, câu CoC, token, chi phí", "coc"),),
        feeds=("coc_label.3", "coc_label.4", "coc_trace"), view="coc",
        how=How(
            steps=(
                "Gửi 8 tin nhắn qua OpenAI Responses API. Tin nhắn cuối là prompt của repo, chỉ thay phần định dạng"
                " đầu ra bằng structured CoC của paper (configs/coc.yaml `structured: true`).",
                "JSON trả về: driving_decision (tối đa 1 quyết định dọc + 1 ngang, hoặc None), critical_components "
                "(loại, mô tả, độ chắc), rồi effect_on_ego_behavior: câu CoC chỉ nhắc các components đã liệt kê.",
                "Causal locality: component phải thấy được tại hoặc trước keyframe.",
                "Model suy luận trước khi trả lời; token suy luận tính tiền như token đầu ra.",
                "Câu trả lời bị cắt, bị từ chối hoặc sai mẫu thì báo lỗi và không ghi gì.",
                "Ghi `cot_<t_us>.yaml`: câu CoC, prompt (ảnh thay bằng tên file), token, chi phí, thời gian chờ.",
                "Chạy lại không trả tiền lần hai: keyframe đã có nhãn thì dùng lại.",
            ),
            params=(
                Param("Model", "run.model", ""),
                Param("Mức suy luận", "run.reasoning_effort", "càng cao càng chậm và tốn token"),
                Param("Token đầu ra tối đa", "run.max_output_tokens", "gồm cả token suy luận"),
                Param("Bản prompt", "run.coc_prompt_version", "prompt của repo autolabeler"),
            ),
            code=(
                "src/tagdrive/coc/label.py: label_keyframe, write_label",
                "src/tagdrive/coc/openai_client.py: ResponsesClient.parse",
                "src/tagdrive/coc/schemas.py",
                "src/tagdrive/coc/prompts/coc_structured.py",
            ),
        ),
    ),
    Step("3", "VLM tự kiểm 3 lượt",
        "VLM chấm lại câu qua 3 lượt: 2 s đầu (bằng chứng), 6 s sau (hành vi), cả 8 s (nguyên nhân).",
        inputs=(Io("câu CoC", "coc"), Io("ảnh của từng lượt: 4 / 12 / 16", "validation")),
        outputs=(Io("coc_eval_stage1..3.json: điểm 0–1, lời giải thích", "validation"),),
        feeds=("coc_label.4", "coc_trace"), view="validation",
        how=How(
            steps=(
                "Lượt 1, bằng chứng: 4 ảnh của 2 s trước keyframe; chấm cảnh mà câu CoC nhắc tới có thấy trong ảnh "
                "không.",
                "Lượt 2, hành vi: 12 ảnh của 6 s sau; chấm hành vi trong câu có khớp với việc xe làm không (dọc, "
                "ngang).",
                "Lượt 3, nguyên nhân: cả 16 ảnh; chấm quan hệ nguyên nhân → hành vi có đúng và có thấy trong video "
                "không.",
                "Mỗi lượt trả điểm 0–1 kèm lời giải thích. Điểm có chữ hallucination là mức bịa: càng thấp càng "
                "tốt.",
                "Dùng lại đúng 16 ảnh 2 Hz của bước gọi VLM (repo cắt video mp4 rồi lấy mẫu 2 ảnh/giây). Lượt đã có"
                " kết quả thì không chạy lại.",
            ),
            params=(
                Param("Model", "run.model", ""),
                Param("Bản prompt 3 lượt", "run.validation_prompt_versions", "prompt của repo autolabeler"),
            ),
            code=(
                "src/tagdrive/coc/validate.py: validate_stage, stage_frames",
                "src/tagdrive/coc/prompts/stage1_evidence.py, stage2_behavior.py, stage3_causal.py",
            ),
        ),
    ),
    Step("4", "Người duyệt",
        "Người xem ảnh, tracker, câu và điểm rồi ghi đúng / sai / chưa chắc.",
        inputs=(Io("ảnh", "front"), Io("tracker", "tracks"), Io("câu CoC", "coc"), Io("điểm 3 lượt", "validation")),
        outputs=(Io("review.yaml", "review"),),
        feeds=("coc_trace", "coc_sample.1"), view="review",
        how=How(
            steps=(
                "Chọn một keyframe; bấm Xem lại 8 s để phát cửa sổ VLM đã thấy, kèm box của tracker.",
                "Đọc câu CoC và điểm 3 lượt, rồi chọn Đúng / Sai / Chưa chắc (phím 1 / 2 / 3). Ghi chú và câu sửa "
                "là tuỳ chọn.",
                "Nháp tự lưu trong trình duyệt. Bấm Lưu mới ghi vào `review.yaml` của lần chạy; bản cũ chép sang "
                "`review.yaml.bak`.",
                "Mẫu C giữ nguyên câu của VLM trong `cot`; kết quả duyệt đi kèm trong `human_review` khi dựng lại "
                "mẫu C.",
            ),
            params=(),
            code=("src/tagdrive/server/review.py: save_review", "src/tagdrive/coc/review.py"),
        ),
    ),
)

COC_SAMPLE = (
    Step("1", "Chọn CoC trace dùng để train",
        "Mỗi keyframe có một CoC trace và kết quả người duyệt. Câu dùng để train: câu người sửa nếu có, câu VLM "
        "nếu người chấm Đúng; còn lại bỏ.",
        inputs=(Io("CoC trace: cot_<t>.yaml", "coc"), Io("điểm 3 lượt tự kiểm", "validation"),
                Io("review.yaml: kết quả người duyệt", "review")),
        outputs=(Io("bảng CoC trace của clip, kèm kết quả duyệt", "labels"),),
        feeds=("coc_sample.2",), view="labels",
        how=How(
            steps=(
                "Đọc CoC trace của từng keyframe đã gán: câu CoC, quyết định lái, critical components.",
                "Ghép với kết quả người duyệt cùng keyframe trong review.yaml.",
                "Quy tắc chọn câu: có câu sửa thì dùng câu sửa; người chấm Đúng thì dùng câu VLM; chấm Sai mà không "
                "sửa, Chưa chắc, hoặc chưa duyệt thì bỏ.",
                "Không lọc theo điểm tự kiểm (paper và repo không đặt ngưỡng); điểm chỉ đi kèm mẫu.",
                "Hiện tại chưa bỏ CoC trace nào, chỉ gắn kết quả duyệt vào mẫu; việc bỏ làm ở bước 4.",
            ),
            params=(),
            code=("src/tagdrive/coc/review.py: load_review, review_for", "src/tagdrive/server/results.py: labels"),
        ),
    ),
    Step("2", "Quan sát và hành động tại keyframe",
        "Lấy ảnh và quỹ đạo đúng tại thời điểm keyframe, như phase 1 lấy mẫu lái tại một t0: 8 camera × 4 ảnh, "
        "16 điểm đã đi, 64 điểm sẽ đi.",
        inputs=(Io("A. Data sau xử lý: ảnh, egomotion, quality.json"), Io("keyframe", "keyframes")),
        outputs=(Io("quan sát (ảnh, quỹ đạo quá khứ) và hành động (quỹ đạo tương lai)", "sample_kf"),),
        feeds=("coc_sample.3",), view="sample_kf",
        how=How(
            steps=(
                "Câu CoC giải thích quyết định tại đúng keyframe, nên quan sát và hành động phải lấy tại t0 = "
                "keyframe; lệch t0 thì ảnh và quỹ đạo không còn khớp câu.",
                "Làm đúng các bước 2–5 của Lấy mẫu dữ liệu (phase 1): tính mốc, kiểm tra, nội suy và đổi về hệ toạ "
                "độ xe lúc t0, chọn 4 frame mỗi camera. Chỉ khác: t0 là keyframe (vd 6.55 s), không phải lưới 0.1 s.",
                "Không chép ảnh: mẫu giữ đường dẫn JPG gốc và chỉ số frame.",
            ),
            params=(),
            code=("src/tagdrive/prep/sample.py: PreparedClip.sample",),
        ),
    ),
    Step("3", "Gắn lý do, ghi mẫu C thô",
        "Thêm câu CoC, quyết định, components, kết quả duyệt và điểm tự kiểm vào mẫu; tính action (gia tốc, độ "
        "cong); ghi samples/<t>.npz + .json.",
        inputs=(Io("quan sát và hành động tại keyframe", "sample_kf"), Io("CoC trace", "coc"),
                Io("review.yaml", "review")),
        outputs=(Io("samples/<t>.npz + .json: mẫu C thô", "sample_c"),),
        feeds=("coc_sample.4", "sample_c"), view="sample_c",
        how=How(
            steps=(
                "Lý do: `cot` (câu CoC), `structured` (quyết định, components), `human_review`, điểm 3 lượt, nguồn "
                "keyframe.",
                "Hành động thêm dạng `action`: 64 cặp (gia tốc m/s², độ cong 1/m) mỗi 0.1 s, tính bằng "
                "`traj_to_action` của Alpamayo 2; chưa chuẩn hoá.",
                "Ghi `samples/<t_us>.npz` (mảng số) và `.json` (phần còn lại) trong thư mục của lần chạy.",
                "Mẫu là bản chụp lúc dựng: duyệt lại thì dựng lại bằng `run_coc_pipeline.py --offline` (không gọi "
                "API).",
            ),
            params=(
                Param("Không gian action", "=unicycle_accel_curvature", "của Alpamayo 2"),
                Param("Số mốc action", "=64, cách 0.1 s", ""),
            ),
            code=("src/tagdrive/coc/sample.py: build_c_sample, traj_actions, write_c_sample",),
        ),
    ),
    Step("4", "Mã hoá và dựng hội thoại",
        "Token quỹ đạo như phase 1; assistant viết <|cot_start|> câu CoC <|cot_end|> rồi 128 token tương lai; "
        "loss trên câu và quỹ đạo; chỉ giữ CoC trace dùng được.",
        inputs=(Io("mẫu C thô", "sample_c"), Io("câu dùng để train (bước 1)", "labels")),
        outputs=(Io("data/samples/phase2: mẫu đưa thẳng vào model"),),
        feeds=("sample_c",), view=None,
        how=How(
            steps=(
                "Bỏ các CoC trace không dùng được theo quy tắc bước 1; lý do bỏ ghi vào dataset.json (`skipped`).",
                "Token quỹ đạo như phase 1: 45 token quá khứ, 128 token tương lai.",
                "Hội thoại theo build_conversation của alpamayo2: user hỏi \"output the chain-of-thought reasoning "
                "of the driving process, then output the future trajectory.\"; assistant viết <|cot_start|> câu "
                "<|cot_end|> rồi 128 token tương lai.",
                "Lúc train, collate đặt nhãn loss trên câu CoC (kể cả 2 dấu cot) và 130 token quỹ đạo.",
                "Ghi data/samples/phase2 cùng dạng phase 1 (samples.jsonl, arrays/, dataset.json).",
            ),
            params=(),
            code=("src/tagdrive/train/phase2.py: choose_cot, export_phase2", "scripts/export_phase2.py",
                  "src/tagdrive/train/collate.py: Phase1Collator.labels"),
        ),
    ),
)

# canvas groups, drawn behind their nodes in this order
GROUPS: tuple[tuple[str, str], ...] = (
    ("prep", "Tiền xử lý"), ("phase0", "Phase 0"), ("phase1", "Phase 1"), ("phase2", "Phase 2"), ("training", "Training"),
)

NODES: tuple[Node, ...] = (
    Node("raw", "data", "Dữ liệu ban đầu",
         "Thư mục clip VF gốc: ảnh JPG của 8 camera, LiDAR, CSV NAV, IMU và tín hiệu xe.",
         (0, 0), f"{DEPRECATED}/Dữ liệu ban đầu.md", "raw", ext_in="xe thu dữ liệu", group="prep"),
    Node("prep", "process", "Chuẩn hoá dữ liệu",
         "Đưa clip VF thô về một dạng chung: một trục thời gian, chỉ mục ảnh từng camera, "
         "quỹ đạo xe và danh sách đoạn lỗi.", (0, 115), _note("Tiền xử lý data/Chuẩn hóa dữ liệu"), steps=PREP,
         group="prep"),
    Node("clip", "data", "A. Data sau xử lý",
         "Clip đã chuẩn hoá. Mọi quy trình phía sau chỉ đọc từ đây, không đọc clip thô.",
         (0, 230), _note("Tiền xử lý data/A. Data sau xử lý"), "clip", group="prep"),
    Node("vqa", "todo", "Mẫu phase 0 (VQA)", "Chưa làm.", (260, 20), group="phase0"),
    Node("sampling", "process", "Lấy mẫu dữ liệu",
         "Cắt clip thành nhiều mẫu lái. Mỗi mẫu lấy tại một thời điểm t0: 4 ảnh mỗi camera ngay trước t0, "
         "quỹ đạo quanh t0 theo toạ độ của xe, token quỹ đạo và hội thoại.",
         (520, 20), _note("Data/Phase 1/Lấy mẫu dữ liệu"), steps=SAMPLING, group="phase1"),
    Node("sample_b", "data", "B. Mẫu lái",
         "Mẫu lái tại từng t0: 4 ảnh × 8 camera, 16 mốc quỹ đạo quá khứ, 64 mốc tương lai, token và hội thoại.",
         (740, 20), _note("Data/Phase 1/B. Mẫu lái"), "sample_b", group="phase1"),
    Node("kf_select", "process", "Chọn keyframe",
         "Tìm những thời điểm ego sắp ra một quyết định lái (đổi hành vi, có xe cắt vào); mỗi keyframe là t0 "
         "của một mẫu phase 2.", (260, 230), _note("Data/Phase 2/Chọn keyframe"), steps=KF_SELECT, group="phase2"),
    Node("coc_label", "process", "Gán nhãn CoC",
         "VLM viết structured CoC cho từng keyframe (quyết định, critical components, câu CoC), tự kiểm 3 lượt; "
         "người duyệt lại từng nhãn.", (480, 230), _note("Data/Phase 2/Gán nhãn CoC"), steps=COC_LABEL,
         group="phase2"),
    Node("coc_trace", "data", "CoC trace",
         "Mỗi keyframe một CoC trace: câu CoC (reasoning trace), quyết định lái và critical components; kèm "
         "điểm tự kiểm và kết quả người duyệt.", (700, 230), _note("Data/Phase 2/CoC trace"), "coc_trace", group="phase2"),
    Node("coc_sample", "process", "Lấy mẫu CoC",
         "Biến mỗi CoC trace đã duyệt thành một mẫu train phase 2: quan sát và hành động lấy tại đúng keyframe, "
         "lý do là câu CoC.",
         (920, 230), _note("Data/Phase 2/Lấy mẫu CoC"), steps=COC_SAMPLE, group="phase2"),
    Node("sample_c", "data", "C. Mẫu CoC",
         "Mẫu train phase 2 (paper Eq. 9): quan sát (ảnh, quỹ đạo đã đi), lý do (câu CoC), hành động (quỹ đạo "
         "sẽ đi).",
         (1140, 230), _note("Data/Phase 2/C. Mẫu CoC"), "sample_c", group="phase2"),
    Node("split", "todo", "Chia tập data theo clip, vùng", "Để sau cùng (mentor 18/11).", (1380, 125),
         _note("Data/Phase 1/Chia tập data theo clip, vùng")),
    Node("train_drive", "todo", "Học lái", "Phase 1: SFT dự đoán quỹ đạo.", (1620, 20),
         _note("Training/Học lái - Supervised finetuning"), group="training", ext_out="model"),
    Node("train_explain", "todo", "Học giải thích", "Phase 2: SFT trên câu CoC + quỹ đạo.", (1620, 230),
         _note("Training/Học giải thích"), group="training", ext_out="model"),
)

EDGES: tuple[Edge, ...] = (
    Edge("raw", "prep"), Edge("prep", "clip"),
    Edge("clip", "vqa", todo=True),
    Edge("clip", "sampling"), Edge("sampling", "sample_b"),
    Edge("clip", "kf_select"), Edge("kf_select", "coc_label"), Edge("coc_label", "coc_trace"),
    Edge("coc_trace", "coc_sample"), Edge("clip", "coc_sample"), Edge("coc_sample", "sample_c"),
    Edge("sample_b", "split", todo=True), Edge("sample_c", "split", todo=True),
    Edge("split", "train_drive", todo=True), Edge("split", "train_explain", todo=True),
    Edge("train_drive", "train_explain", todo=True),
)

_BY_ID = {n.id: n for n in NODES}


def node(node_id: str) -> Node:
    return _BY_ID[node_id]


def resolve(ref: str) -> tuple[Node, Step | None]:
    """'node' or 'node.step' -> (node, step)."""
    nid, _, no = ref.partition(".")
    n = _BY_ID[nid]
    if not no:
        return n, None
    return n, next(s for s in n.steps if s.no == no)


# Why each step exists, one line, shown above the step card ("Mục đích"); key "<node>.<step>"
WHY = {
    "prep.1": "Mỗi cảm biến ghi theo đồng hồ riêng; cần một trục thời gian chung và tìm nhanh ảnh của một camera tại một thời điểm.",
    "prep.2": "Để biết camera, LiDAR, NAV đặt ở đâu trên xe, nhờ đó đổi được giữa ảnh, mặt đường và toạ độ xe.",
    "prep.3": "Quỹ đạo xe (vị trí theo mét + hướng) là thứ model học dự đoán; NAV thô chỉ có lat/lon, góc, giờ GPS.",
    "prep.4": "Để các bước sau tránh lấy mẫu ở chỗ dữ liệu hỏng (mất ảnh, định vị kém).",
    "sampling.1": "Mỗi t0 có thể thành một mẫu train; quét dày để lấy được nhiều mẫu từ một clip.",
    "sampling.2": "Cố định các thời điểm cần quỹ đạo và ảnh, đúng cấu hình của Alpamayo 2 (1.5 s trước, 6.4 s sau).",
    "sampling.3": "Bỏ những t0 thiếu dữ liệu hoặc chạm chỗ hỏng, để không sinh mẫu thiếu hay sai.",
    "sampling.4": "NAV không trùng mốc 0.1 s; model học trong hệ toạ độ của chính xe, không phụ thuộc xe đang ở đâu trên bản đồ.",
    "sampling.5": "Cho model thấy cảnh xung quanh ngay trước t0, mà không lộ ảnh của tương lai.",
    "sampling.6": "Model chỉ đọc token: quá khứ của xe phải thành chuỗi số nguyên như cách Alpamayo 2 mã hoá.",
    "sampling.7": "Model nói quỹ đạo tương lai bằng 128 token (gia tốc, độ cong), mượt và gần với cách điều khiển xe.",
    "sampling.8": "Model VLA học từ hội thoại; dựng đúng như build_conversation để dùng được checkpoint Alpamayo 2.",
    "sampling.9": "Ghi một lần để train đọc thẳng, không phải chạy lại cả quy trình.",
    "kf_select.1": "Biết xe mình làm gì và lúc nào (tăng tốc, phanh, rẽ), để tìm các thời điểm xe ra quyết định.",
    "kf_select.2": "Lúc ego bắt đầu đổi hành vi (phanh, rẽ) là lúc vừa ra quyết định; đó là chỗ có thể hỏi vì sao.",
    "kf_select.3": "Kịch bản cut-in của paper: xe cắt vào là nguyên nhân rõ ràng cho quyết định của ego.",
    "kf_select.4": "VLM cần 2 s ảnh trước keyframe (tìm nguyên nhân) và 6 s sau (xem ego đã làm gì).",
    "kf_select.5": "Hai ứng viên sát nhau cho cùng một câu CoC; gộp để không trả tiền hai lần cho một quyết định.",
    "kf_select.6": "Mỗi keyframe sẽ thành một mẫu C, nên phải lấy được mẫu lái đủ dữ liệu tại đó.",
    "coc_label.1": "VLM cần thấy trước và sau quyết định, kèm số liệu của xe, mới giải thích đúng được.",
    "coc_label.2": "Viết câu giải thích (CoC) tự động thay cho người viết tay.",
    "coc_label.3": "VLM có thể bịa; VLM tự chấm lại để có thêm tín hiệu cho người duyệt (không thay người duyệt).",
    "coc_label.4": "Máy không biết câu đúng hay sai; người xác nhận để dữ liệu train đáng tin.",
    "coc_sample.1": "Chỉ câu đã được người xác nhận (hoặc người sửa) mới đáng để model học theo.",
    "coc_sample.2": "Câu CoC giải thích đúng khoảnh khắc keyframe, nên ảnh và quỹ đạo phải lấy đúng tại đó.",
    "coc_sample.3": "Gom đủ ba phần của paper Eq. 9 vào một mẫu: thấy gì, vì sao, làm gì.",
    "coc_sample.4": "Model chỉ đọc hội thoại đã tách token; câu CoC nằm giữa quan sát và quỹ đạo.",
}


def graph_dict() -> dict:
    """JSON-ready graph: nodes with their inputs/outputs (from edges) and steps."""
    nodes = []
    for n in NODES:
        d = asdict(n)
        d["steps"] = [{**asdict(s), "why": WHY.get(f"{n.id}.{s.no}")} for s in n.steps]
        d["inputs"] = [e.source for e in EDGES if e.target == n.id]
        d["outputs"] = [e.target for e in EDGES if e.source == n.id]
        nodes.append(d)
    return {"nodes": nodes, "edges": [asdict(e) for e in EDGES],
            "groups": [{"id": gid, "label": label} for gid, label in GROUPS]}
