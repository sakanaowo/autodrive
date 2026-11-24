"""Pipeline description the UI graph is generated from. Not editable from the web.

Process steps are numbered like the top-level `N. ` lines of the vault note (tests check this);
steps the note does not have are marked `added`. Each step says what goes in, what it does, what comes
out and which step / node uses the result (`feeds`: "node" or "node.step"). `view` names the picture
the UI draws for it on the selected clip.

An input / output may name a quick view (`Io.ref`, one of PREVIEWS): clicking it in the UI opens a card
with that item's data at the cursor. `how` is the detailed method behind "Làm gì": sub-steps, the
parameters (values read at request time from what the clip / run actually used, see how.py) and code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

NOTES = "04 - Notes/Dataset - deprecated"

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
    pos: tuple[float, float]  # compact layout: main flow on row 0, the B branch below
    note: str | None = None  # path inside the vault
    view: str | None = None  # picture of a data node
    steps: tuple[Step, ...] = ()
    ext_in: str | None = None  # source outside the graph
    ext_out: str | None = None  # consumer outside the graph


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    todo: bool = False


def _note(name: str) -> str:
    return f"{NOTES}/{name}.md"


PREP = (
    Step("1", "Lập mốc thời gian", "Lấy frame sớm nhất trong 8 camera làm mốc 0 s; mọi thời điểm sau đó tính bằng µs.",
         (Io("tên file JPG `<giây>-<nano giây>` của 8 camera", "frames"),),
         (Io("meta.json: mốc 0, độ dài clip", "meta"),),
         ("prep.2", "prep.4"), "sensors",
         how=How((
             "Đọc tên mọi file ảnh của từng camera CAM_P_*; tên `<giây>-<nano giây>.jpg` là lúc chụp theo đồng hồ "
             "máy ghi (epoch).",
             "Lấy thời điểm nhỏ nhất trong 8 camera làm mốc 0 (`t_origin_epoch_ns` trong meta.json).",
             "Mọi thời điểm khác (ảnh, NAV, CSV) đổi về µs tính từ mốc này; dữ liệu ghi trước mốc có t âm.",
             "Độ dài clip = frame cuối muộn nhất trong các camera.",
         ), (Param("Camera", "=CAM_P_* (8 camera thường)", "camera mắt cá CAM_F_* bỏ qua"),),
             ("src/tagdrive/prep/convert.py: _write_clip", "src/tagdrive/data/frames.py: stamped_images"))),
    Step("2", "Chỉ mục ảnh", "Mỗi frame một dòng (thời điểm, tên file); không chép ảnh.",
         (Io("thư mục CAMERA/<camera>", "cameras"),), (Io("camera/<camera>.timestamps.parquet", "frames"),),
         ("prep.5", "a_to_b.6", "a_to_c.0", "a_to_c.3"), "cameras",
         how=How((
             "Với mỗi camera, sắp các file ảnh theo thời điểm trong tên.",
             "Ghi mỗi frame một dòng: `frame_idx`, `t_us` (trên trục clip), `src_name` (tên file gốc).",
             "Không chép, không nén ảnh: bước sau mở thẳng file JPG gốc qua `src_name` (meta.json ghi thư mục gốc).",
         ), (), ("src/tagdrive/prep/convert.py: index_camera",))),
    Step("3", "Calibration", "Chọn bộ thông số có hiệu lực vào ngày của clip, gom vào một file.",
         ("Calibration_params/*.json",), (Io("calibration.json", "calibration"),), ("prep.4", "a_to_c.0"), "lidar",
         how=How((
             "Đọc `*_Extrinsics_By_Dates.json`, chọn giai đoạn có valid_from ≤ ngày của clip < valid_to "
             "(ngày lấy từ tên thư mục clip).",
             "Đọc `*_Intrinsics.json`: ma trận camera (tiêu cự, tâm ảnh) và hệ số méo của từng camera.",
             "Gom vào calibration.json kèm quy ước: hệ xe x trước, y trái, z lên (mét); extrinsic camera là xe → "
             "camera (trục OpenCV); LiDAR, IMU, NAV là cảm biến → xe.",
             "`sensor_offset_ms` chép nguyên, chưa áp vào thời gian (chưa rõ dấu).",
         ), (), ("src/tagdrive/data/calib.py: load_calibration_period",))),
    Step("4", "Egomotion", "GPSTime đổi sang UTC; lat/lon đổi sang mét (ENU, gốc tại điểm NAV đầu); góc đổi sang "
         "phép quay 3D; dời về gốc xe bằng extrinsic NAV.",
         (Io("CSV NAV ~100 Hz: GPSTime, lat/lon/alt, heading/pitch/roll, vận tốc, độ lệch chuẩn", "nav"),
          Io("calibration.json", "calibration")),
         (Io("egomotion.parquet: vị trí, hướng, vận tốc của xe theo thời gian", "egomotion"),),
         ("prep.5", "a_to_b.4", "a_to_c.1"), "trajectory",
         how=How((
             "Đọc 15 cột của NAV (tô vàng trong bảng NAV ở dưới).",
             "Thời gian: GPSWeek + GPSTime đổi ra UTC (trừ giây nhuận), rồi cộng độ lệch trung vị giữa đồng hồ "
             "máy ghi và UTC để NAV cùng đồng hồ với camera. Cột Timestamp rung ~10 ms nên không dùng trực tiếp.",
             "Vị trí: lat/lon/alt → toạ độ ECEF → ENU (mét theo hướng đông, bắc, lên), gốc tại dòng NAV đầu.",
             "Hướng: Heading/Pitch/Roll → phép quay 3D (thứ tự z, x, y; heading 0 = bắc, theo chiều kim đồng hồ).",
             "Dời từ chỗ gắn NAV về gốc xe bằng extrinsic NAV trong calibration.json.",
             "Vận tốc lấy thẳng Ve/Vn/Vu; pos_std = max(Latitude_std, Longitude_std); heading_std giữ nguyên.",
         ), (Param("Giây nhuận GPS", "=18 s", "GPS chạy trước UTC 18 s (không đổi từ 2017)"),
             Param("Hình Trái Đất", "=WGS84", "dùng để đổi lat/lon sang mét")),
             ("src/tagdrive/prep/egomotion.py: load_nav_egomotion", "src/tagdrive/prep/egomotion.py: nav_time_ns",
              "src/tagdrive/prep/egomotion.py: geodetic_to_enu, nav_attitude, apply_mount"))),
    Step("5", "Kiểm tra chất lượng", "Đánh dấu khoảng mất frame, định vị kém, tốc độ lệch giữa NAV và xe.",
         (Io("chỉ mục ảnh", "frames"), Io("egomotion", "egomotion"), Io("CSV VEHICLE_INFO", "vehicle_info")),
         (Io("quality.json: các đoạn lỗi", "quality"),), ("a_to_b.2", "a_to_c.2"), "quality",
         how=How((
             "Mất frame: khoảng giữa 2 frame liền nhau của một camera lớn hơn hệ số × khoảng trung vị của camera đó.",
             "Định vị kém: pos_std hoặc heading_std của egomotion vượt ngưỡng.",
             "Tốc độ lệch: tốc độ tính từ vị trí egomotion (mỗi 0.1 s) lệch tốc độ xe báo (VEHICLE_INFO, km/h → m/s) "
             "quá ngưỡng, kéo dài ít nhất thời gian tối thiểu.",
             "Ghi các đoạn vào quality.json. Mẫu lái và keyframe có cửa sổ chạm đoạn lỗi sẽ bị loại; mất frame chỉ "
             "tính cho camera mẫu đó dùng.",
         ), (Param("Hệ số mất frame", "prep.camera_gap_factor", "× khoảng trung vị giữa 2 frame"),
             Param("Lệch chuẩn vị trí tối đa", "prep.pos_std_max_m", "mét"),
             Param("Lệch chuẩn hướng tối đa", "prep.heading_std_max_deg", "độ"),
             Param("Lệch tốc độ tối đa", "prep.speed_diff_max_mps", "m/s"),
             Param("Lệch tốc độ kéo dài tối thiểu", "prep.speed_mismatch_min_s", "giây")),
             ("src/tagdrive/prep/quality.py: camera_gaps, nav_poor, speed_mismatch",))),
)

A_TO_B = (
    Step("1", "Chọn t0", "Quét cả clip, 10 mốc mỗi giây.", ("trục thời gian của clip",),
         (Io("các t0 ứng viên", "t0s"),), ("a_to_b.2",), "valid_t0",
         how=How((
             "Lấy t0 cách nhau 0.1 s, từ 0 tới hết clip (theo độ dài trong meta.json).",
             "Mỗi t0 là một mẫu lái tiềm năng: lúc đó xe đã thấy gì (4 ảnh ngay trước) và sẽ đi đâu (quỹ đạo sau).",
         ), (Param("Khoảng giữa 2 t0", "=0.1 s", "10 mốc mỗi giây"),),
             ("src/tagdrive/prep/sample.py: PreparedClip.valid_t0s", "src/tagdrive/server/samples.py: t0s"))),
    Step("2", "Kiểm tra t0", "Giữ t0 có đủ quỹ đạo từ t0 − 1.5 s tới t0 + 6.4 s, đủ 4 ảnh từ t0 − 0.3 s, "
         "và không chạm đoạn lỗi.",
         (Io("t0 ứng viên", "t0s"), Io("egomotion", "egomotion"), Io("chỉ mục ảnh", "frames"),
          Io("quality.json", "quality")),
         (Io("các t0 hợp lệ", "t0s"),), ("a_to_b.3",), "valid_t0",
         how=How((
             "Quỹ đạo: cả cửa sổ t0 − 1.5 s tới t0 + 6.4 s phải nằm trong egomotion, nếu không thì loại "
             "(lý do: ngoài quỹ đạo).",
             "Ảnh: t0 − 0.3 s tới t0 phải nằm trong khoảng ghi của mọi camera mẫu dùng, nếu không thì loại "
             "(lý do: ngoài ảnh camera).",
             "Đoạn định vị kém hoặc tốc độ lệch chạm cửa sổ quỹ đạo thì loại.",
             "Đoạn mất frame chạm cửa sổ ảnh thì loại; chỉ tính camera mẫu dùng.",
         ), (Param("Quá khứ", "=16 mốc, 1.5 s", ""),
             Param("Tương lai", "=64 mốc, 6.4 s", ""),
             Param("Ảnh mỗi camera", "=4, cách 0.1 s", "")),
             ("src/tagdrive/prep/sample.py: PreparedClip.check", "src/tagdrive/prep/quality.py: overlaps"))),
    Step("3", "Tính các mốc", "16 mốc quá khứ, 64 mốc tương lai cách nhau 0.1 s, 4 mốc ảnh.", ("t0",),
         (Io("80 mốc quỹ đạo", "sample_b"), Io("4 mốc ảnh", "sample_images")), ("a_to_b.4", "a_to_b.6"), "sample_times",
         how=How((
             "Quá khứ: 16 mốc t0 − 1.5 s … t0, cách 0.1 s (mốc cuối chính là t0).",
             "Tương lai: 64 mốc t0 + 0.1 s … t0 + 6.4 s.",
             "Ảnh: 4 mốc t0 − 0.3 s … t0 cho mỗi camera.",
         ), (Param("Khoảng giữa 2 mốc", "=0.1 s", "giống loader của Alpamayo"),),
             ("src/tagdrive/prep/sample.py: PreparedClip._times",))),
    Step("4", "Nội suy", "NAV không rơi đúng mốc: vị trí nội suy bằng spline, hướng bằng slerp.",
         (Io("egomotion ~100 Hz", "egomotion"), Io("80 mốc", "sample_b")),
         (Io("vị trí + hướng tại 80 mốc", "sample_b"),), ("a_to_b.5",), "interp",
         how=How((
             "Egomotion có ~100 dòng mỗi giây nhưng thời điểm không trùng đúng các mốc 0.1 s.",
             "Vị trí: spline bậc ba (CubicSpline) qua các dòng egomotion, rồi đọc giá trị tại 80 mốc.",
             "Hướng: nội suy cầu (slerp) giữa hai phép quay gần nhất.",
             "Cách làm giống hàm interpolate của physical_ai_av, kể cả việc tính thời gian từ dòng egomotion đầu.",
         ), (), ("src/tagdrive/prep/sample.py: PreparedClip.sample", "src/tagdrive/prep/egomotion.py: interpolate"))),
    Step("5", "Đổi toạ độ", "Gốc đặt tại xe lúc t0, trục x theo mũi xe, y sang trái.",
         (Io("vị trí + hướng (ENU)", "egomotion"),),
         (Io("ego_history_xyz/rot", "sample_b"), Io("ego_future_xyz/rot", "sample_b")), ("a_to_b.8",), "traj_b",
         how=How((
             "Lấy vị trí và hướng của xe lúc t0 làm gốc.",
             "Mọi điểm khác: trừ vị trí lúc t0, rồi quay ngược theo hướng lúc t0: xyz_local = R0⁻¹ (xyz − xyz0).",
             "Hướng: rot_local = R0⁻¹ R, lưu thành ma trận 3 × 3.",
             "Kết quả: điểm quá khứ cuối là (0, 0, 0); quỹ đạo đi thẳng thì nằm dọc trục x.",
         ), (), ("src/tagdrive/prep/sample.py: to_t0_frame",))),
    Step("6", "Lấy ảnh", "Mỗi camera, mỗi mốc ảnh: frame gần nhất tại hoặc trước mốc.",
         (Io("chỉ mục ảnh 8 camera", "frames"),), (Io("8 × 4 ảnh", "sample_images"),), ("a_to_b.7", "a_to_b.8"),
         "sample_b_images",
         how=How((
             "Với mỗi camera và mỗi mốc ảnh, lấy frame mới nhất có thời điểm không sau mốc, như VideoReader của "
             "physical_ai_av chọn frame.",
             "Đọc file JPG gốc qua chỉ mục ảnh; không dùng video nén.",
         ), (), ("src/tagdrive/prep/sample.py: PreparedClip.sample, read_image",))),
    Step("7", "Ghi thời gian ảnh", "Ghi thời điểm thật của từng ảnh đã lấy.", (Io("8 × 4 ảnh", "sample_images"),),
         (Io("absolute / relative_timestamps", "sample_images"), Io("camera_tmin", "sample_b"),
          Io("ego_t0_relative", "sample_b")), ("a_to_b.8",), "sample_b_images",
         how=How((
             "absolute_timestamps: thời điểm thật của từng ảnh đã chọn (µs trên trục clip), khác mốc vài chục ms.",
             "camera_tmin: ảnh sớm nhất trong tất cả ảnh đã chọn.",
             "relative_timestamps: giây tính từ camera_tmin; ego_t0_relative: t0 tính từ camera_tmin.",
         ), (), ("src/tagdrive/prep/sample.py: PreparedClip.sample",))),
    Step("8", "Đóng gói", "Gom thành một mẫu, cùng khoá với loader của Alpamayo.",
         (Io("quỹ đạo", "sample_b"), Io("ảnh", "sample_images"), Io("thời gian ảnh", "sample_images")),
         (Io("mẫu B tại t0", "sample_b"),), ("sample_b", "b_to_c.2"), "sample_keys",
         how=How((
             "Gom các mảng thành một dict có khoá giống load_physical_aiavdataset của alpamayo2, không có chiều batch.",
             "Thêm image_frame_idx và image_files (tagdrive thêm) để biết ảnh lấy từ file nào.",
             "Mẫu B không ghi ra đĩa: tạo khi cần từ clip chuẩn (bước B → C ghi mẫu tại keyframe).",
         ), (), ("src/tagdrive/prep/sample.py: PreparedClip.sample, load_sample",))),
)

A_TO_C = (
    Step("0", "Chọn clip: gán tag cut-in", "Paper chọn clip theo tình huống bằng luật; ở đây là luật cut-in (CutInTagger). "
         "YOLO + ByteTrack theo dõi ô tô; chân box chiếu xuống mặt đường ra khoảng cách ngang; "
         "luật: xe từ ngoài đi vào làn ego (biên làn từ vạch sơn) là cut-in.",
         (Io("ảnh CAM_P_F 30 Hz", "front"), Io("calibration.json", "calibration"),
          Io("LiDAR (độ cao mặt đường)", "lidar")),
         (Io("tracks.csv: từng xe theo thời gian", "tracks"), Io("tags.jsonl: tag cut-in (bắt đầu, kết thúc)", "tags")),
         ("a_to_c.2",), "tracker",
         how=How((
             "YOLO tìm ô tô, xe buýt, xe tải trên từng ảnh CAM_P_F; ByteTrack nối các box qua frame thành từng xe "
             "có số hiệu. Xe máy chưa tính.",
             "Chân box (giữa cạnh dưới) chiếu xuống mặt đường bằng calibration, với độ cao mặt đường lấy từ LiDAR: "
             "ra khoảng cách phía trước và lệch ngang (mét). Box chạm mép dưới ảnh bị bỏ vì không thấy chỗ bánh chạm đất.",
             "Biên làn ego theo thời gian lấy từ vạch sơn trên ảnh nhìn từ trên xuống; không thấy vạch thì dùng "
             "± nửa bề rộng làn.",
             "Vị trí làm mượt (trung vị trượt). Với từng xe: ở phía trước nhưng ngoài làn đủ lâu, rồi nằm trong làn "
             "liên tục đủ lâu → một tag cut-in.",
             "Bắt đầu: lùi từ lúc vào làn chừng nào xe còn dịch về phía làn ego nhanh hơn ngưỡng (theo paper "
             "Alpamayo-R1, Tab. 3). Kết thúc: lúc cả hai góc dưới của box đã nằm trong làn.",
         ), (Param("Model", "cut_in.config.model", "YOLO dùng để tìm xe"),
             Param("Loại xe", "cut_in.config.classes", "chỉ tính các loại này"),
             Param("Độ tin cậy tối thiểu", "cut_in.config.conf", "box thấp hơn bị bỏ"),
             Param("Độ cao mặt đường", "cut_in.ground_z", "mét, trong hệ xe"),
             Param("Xa nhất", "cut_in.config.max_fwd_m", "mét phía trước; xa hơn chiếu xuống đường kém tin cậy"),
             Param("Nửa bề rộng làn", "cut_in.config.lane_half_width_m", "mét, dùng khi không thấy vạch sơn"),
             Param("Ở ngoài làn tối thiểu", "cut_in.config.min_out_s", "giây"),
             Param("Ở trong làn tối thiểu", "cut_in.config.min_in_s", "giây"),
             Param("Tốc độ dịch ngang để tính bắt đầu", "cut_in.config.start_lat_speed_mps", "m/s"),
             Param("Cửa sổ làm mượt", "cut_in.config.smooth_s", "giây")),
             ("src/tagdrive/taggers/cut_in.py: CutInTagger.track, _detect_track, _make_tag", "src/tagdrive/data/calib.py: image_to_ground",
              "src/tagdrive/lane.py: estimate_lane"))),
    Step("1", "Meta-action", "Cắt quỹ đạo thành đoạn khi gia tốc hoặc độ cong vượt ngưỡng, đặt tên từng đoạn, "
         "gộp đoạn quá ngắn.", (Io("egomotion 10 Hz: tốc độ, hướng xe", "egomotion"),),
         (Io("đoạn hành vi dọc (tăng / giảm / giữ tốc)", "meta_action"),
          Io("đoạn hành vi ngang (đi thẳng / đánh lái)", "meta_action")),
         ("a_to_c.2", "a_to_c.3"), "meta_action",
         how=How((
             "Lấy egomotion 10 Hz trên khoảng camera ghi: vị trí nội suy spline, hướng nội suy slerp, tốc độ từ vx, vy.",
             "Dọc: gia tốc = độ đổi tốc độ mỗi 0.1 s, làm mượt 5 mốc. Cắt đoạn mỗi khi gia tốc đi qua một ngưỡng "
             "(có vùng trễ 15% để không nhảy qua lại) hoặc tốc độ qua ±0.3 m/s.",
             "Ngang: độ đổi hướng trên mỗi mét đi được, làm mượt 5 mốc. Cắt đoạn mỗi khi đi qua một ngưỡng.",
             "Đặt tên đoạn theo giá trị trung bình trong đoạn. Dọc: tăng / giảm tốc nhẹ khi gia tốc TB 0.15–1.4 m/s² "
             "và tốc độ đổi ≥ 0.8 m/s, mạnh khi > 1.4 m/s², còn lại giữ tốc. Ngang: đánh lái khi ≥ 0.0015 rad/m và "
             "tổng đổi hướng ≥ 0.015 rad, gắt khi ≥ 0.05 rad/m và ≥ 0.2 rad, còn lại đi thẳng.",
             "Gộp đoạn quá ngắn vào đoạn bên cạnh.",
             "Kênh làn (chuyển làn) cần HD map nên bỏ qua.",
         ), (Param("Tần số", "=10 Hz", "repo giả định 0.1 s giữa 2 mốc"),
             Param("Ngưỡng cắt dọc", "=±0.1, ±1.25 m/s²", "gia tốc đã làm mượt"),
             Param("Ngưỡng cắt ngang", "=±0.001, ±0.05 rad/m", "độ đổi hướng trên mỗi mét"),
             Param("Đoạn dọc ngắn nhất", "=0.8 s (giữ tốc: 1.2 s)", "ngắn hơn thì gộp"),
             Param("Đoạn ngang ngắn nhất", "=1.0 s", "ngắn hơn thì gộp")),
             ("src/tagdrive/taggers/meta_action.py: run_meta_action",
              "third_party/alpamayo_coc/meta_action/processor/longitudinal, lateral",
              "third_party/alpamayo_coc/meta_action/cleaning.py"))),
    Step("2", "Chọn keyframe", "Lấy lúc bắt đầu mỗi đoạn hành vi và mỗi cut-in; giữ mốc đủ 2 s trước, 6 s sau; "
         "gộp mốc cách nhau < 0.5 s.",
         (Io("đoạn meta-action", "meta_action"), Io("tag cut-in", "tags"), Io("quality.json", "quality")),
         (Io("keyframes.json: mốc dùng / bị loại và lý do", "keyframes"),), ("a_to_c.3", "b_to_c.2"), "keyframes",
         how=How((
             "Ứng viên: đầu mỗi đoạn meta-action dài ít nhất 1 s (cả dọc lẫn ngang) và đầu mỗi cut-in.",
             "Vùng hợp lệ: từ frame CAM_P_F đầu + 2 s tới frame cuối − 6 s, để đủ 16 ảnh của cửa sổ 8 s.",
             "Ứng viên ngoài vùng bị loại. Riêng cut-in bắt đầu trước vùng thì dời tới đầu vùng, vì lúc đó cut-in "
             "vẫn đang diễn ra.",
             "Gộp các mốc cách mốc đầu nhóm dưới ngưỡng gộp: giữ thời điểm đầu, nối các nguồn.",
             "Kiểm tra từng mốc: có mẫu lái hợp lệ tại đó (không chạm đoạn lỗi), và mỗi mốc 2 Hz có frame CAM_P_F "
             "cũ không quá 0.1 s.",
         ), (Param("Trước mốc", "coc.history_s", "giây ảnh cần có trước keyframe"),
             Param("Sau mốc", "coc.future_s", "giây ảnh cần có sau keyframe"),
             Param("Ngưỡng gộp", "coc.merge_keyframes_s", "giây"),
             Param("Đoạn ngắn nhất làm ứng viên", "=1.0 s", "giống keyframe_auto_select của repo"),
             Param("Tuổi frame tối đa", "=0.1 s", "frame lấy cho mốc 2 Hz"),
             Param("Camera", "coc.camera", "camera VLM xem")),
             ("src/tagdrive/coc/keyframes.py: select_keyframes", "src/tagdrive/coc/keyframes.py: meta_action_keyframes, cut_in_keyframes",
              "src/tagdrive/coc/keyframes.py: merge_keyframes, check_keyframe"))),
    Step("3", "Cắt cửa sổ 8 s", "16 ảnh 2 ảnh/giây (−2 s … +5.5 s); meta-action và tốc độ viết thành chữ, "
         "mỗi 0.5 s một dòng.",
         (Io("keyframe", "keyframes"), Io("ảnh CAM_P_F", "front"), Io("meta-action", "meta_action"),
          Io("tốc độ", "egomotion")),
         (Io("prompt: 8 tin nhắn, 16 ảnh", "prompt"),), ("a_to_c.4", "a_to_c.5"), "window16",
         how=How((
             "16 thời điểm quanh keyframe: −2.0 s … +5.5 s, cách nhau 0.5 s (2 ảnh mỗi giây).",
             "Mỗi thời điểm lấy frame CAM_P_F mới nhất không sau thời điểm đó, cũ không quá 0.1 s; gửi nguyên "
             "file JPG gốc với `detail: high`.",
             "Meta-action viết thành chữ, mỗi ảnh một dòng `(t=-2.0s) longitudinal: ..., lateral: ..., lane: ...`. "
             "Lane luôn là Not Available vì không có HD map.",
             "Tốc độ viết thành chữ ở 17 mốc (−2.0 … +6.0 s), tách tốc độ dọc và tốc độ ngang (dương là sang phải).",
             "Ghép thành 8 tin nhắn theo thứ tự CoCAgent của repo: lời dặn hệ thống, giới thiệu ảnh, 16 ảnh, giới "
             "thiệu meta-action, các dòng meta-action, giới thiệu tốc độ, các dòng tốc độ, câu hỏi và mẫu đầu ra.",
         ), (Param("Camera", "run.camera", "camera VLM xem"),
             Param("Trước keyframe", "coc.history_s", "giây"),
             Param("Sau keyframe", "coc.future_s", "giây"),
             Param("Khoảng giữa 2 ảnh", "coc.step_s", "giây"),
             Param("Đưa hành vi ngang vào prompt", "run.feed_lateral_meta_action", "repo gốc không đưa"),
             Param("Độ phân giải ảnh", "coc.image_detail", "high: gửi ảnh gốc, không thu nhỏ")),
             ("src/tagdrive/coc/vlm_input.py: coc_messages, select_frames",
              "src/tagdrive/coc/vlm_input.py: meta_action_text, ego_speed_text", "src/tagdrive/coc/prompts/coc.py"))),
    Step("4", "Gọi VLM", "VLM đọc prompt, trả một câu: nguyên nhân → hành vi của xe.", (Io("prompt", "prompt"),),
         (Io("cot_<t>.yaml: câu CoC, token, chi phí", "coc"),), ("a_to_c.5", "a_to_c.6", "b_to_c.1"), "coc",
         how=How((
             "Gửi 8 tin nhắn qua OpenAI Responses API, bắt đầu ra là JSON đúng mẫu (trường `effect_on_ego_behavior`).",
             "Model suy luận trước khi trả lời; token suy luận tính tiền như token đầu ra.",
             "Câu trả lời bị cắt, bị từ chối hoặc sai mẫu thì báo lỗi và không ghi gì.",
             "Ghi `cot_<t_us>.yaml`: câu CoC, prompt (ảnh thay bằng tên file), token, chi phí, thời gian chờ.",
             "Chạy lại không trả tiền lần hai: keyframe đã có nhãn thì dùng lại.",
         ), (Param("Model", "run.model", ""),
             Param("Mức suy luận", "run.reasoning_effort", "càng cao càng chậm và tốn token"),
             Param("Token đầu ra tối đa", "run.max_output_tokens", "gồm cả token suy luận"),
             Param("Bản prompt", "run.coc_prompt_version", "prompt của repo autolabeler")),
             ("src/tagdrive/coc/label.py: label_keyframe, write_label",
              "src/tagdrive/coc/openai_client.py: ResponsesClient.parse", "src/tagdrive/coc/schemas.py"))),
    Step("5", "Kiểm tra nhãn", "VLM chấm lại câu qua 3 lượt: 2 s đầu (bằng chứng), 6 s sau (hành vi), "
         "cả 8 s (nguyên nhân).", (Io("câu CoC", "coc"), Io("ảnh của từng lượt: 4 / 12 / 16", "validation")),
         (Io("coc_eval_stage1..3.json: điểm 0–1, lời giải thích", "validation"),), ("a_to_c.6", "b_to_c.1"),
         "validation",
         how=How((
             "Lượt 1, bằng chứng: 4 ảnh của 2 s trước keyframe; chấm cảnh mà câu CoC nhắc tới có thấy trong ảnh không.",
             "Lượt 2, hành vi: 12 ảnh của 6 s sau; chấm hành vi trong câu có khớp với việc xe làm không (dọc, ngang).",
             "Lượt 3, nguyên nhân: cả 16 ảnh; chấm quan hệ nguyên nhân → hành vi có đúng và có thấy trong video không.",
             "Mỗi lượt trả điểm 0–1 kèm lời giải thích. Điểm có chữ hallucination là mức bịa: càng thấp càng tốt.",
             "Dùng lại đúng 16 ảnh 2 Hz của bước gọi VLM (repo cắt video mp4 rồi lấy mẫu 2 ảnh/giây). Lượt đã có "
             "kết quả thì không chạy lại.",
         ), (Param("Model", "run.model", ""),
             Param("Bản prompt 3 lượt", "run.validation_prompt_versions", "prompt của repo autolabeler")),
             ("src/tagdrive/coc/validate.py: validate_stage, stage_frames",
              "src/tagdrive/coc/prompts/stage1_evidence.py, stage2_behavior.py, stage3_causal.py"))),
    Step("6", "Người duyệt", "Người xem ảnh, tracker, câu và điểm rồi ghi đúng / sai / chưa chắc.",
         (Io("ảnh", "front"), Io("tracker", "tracks"), Io("câu CoC", "coc"), Io("điểm 3 lượt", "validation")),
         (Io("review.yaml", "review"),), ("b_to_c.1", "b_to_c.3"), "review", added=True,
         how=How((
             "Chọn một keyframe; bấm Xem lại 8 s để phát cửa sổ VLM đã thấy, kèm box của tracker.",
             "Đọc câu CoC và điểm 3 lượt, rồi chọn Đúng / Sai / Chưa chắc (phím 1 / 2 / 3). Ghi chú và câu sửa là "
             "tuỳ chọn.",
             "Nháp tự lưu trong trình duyệt. Bấm Lưu mới ghi vào `review.yaml` của lần chạy; bản cũ chép sang "
             "`review.yaml.bak`.",
             "Mẫu C giữ nguyên câu của VLM trong `cot`; kết quả duyệt đi kèm trong `human_review` khi dựng lại mẫu C.",
         ), (), ("src/tagdrive/server/review.py: save_review", "src/tagdrive/coc/review.py"))),
)

B_TO_C = (
    Step("1", "Đọc nhãn", "Ghép câu CoC, điểm 3 lượt và kết quả người duyệt theo (clip, keyframe); chưa lọc theo điểm.",
         (Io("cot_*.yaml", "coc"), Io("coc_eval_stage1..3.json", "validation"), Io("review.yaml", "review")),
         (Io("danh sách (clip, keyframe, câu, điểm, kết quả duyệt)", "labels"),), ("b_to_c.2",), "labels",
         how=How((
             "Với mỗi keyframe có nhãn trong lần chạy: đọc câu CoC từ `cot_<t_us>.yaml`.",
             "Lấy kết quả 3 lượt kiểm tra cùng khoá `<clip>_<t_us>` trong `coc_eval_stage1..3.json`.",
             "Lấy kết quả người duyệt của keyframe trong `review.yaml` (nếu đã duyệt).",
             "Chưa bỏ câu nào theo điểm: điểm và kết quả duyệt đi kèm mẫu để bên train tự lọc.",
         ), (), ("src/tagdrive/coc/pipeline.py: run_clip", "src/tagdrive/server/results.py: labels"))),
    Step("2", "Mẫu lái tại keyframe", "Chạy lại A → B với t0 = keyframe.",
         ("A. Clip chuẩn", Io("keyframe", "keyframes")), (Io("mẫu B tại keyframe", "sample_kf"),), ("b_to_c.3",),
         "sample_kf",
         how=How((
             "Gọi đúng hàm tạo mẫu B của A → B với t0 = thời điểm keyframe.",
             "Không đọc điểm ảnh: mẫu giữ chỉ số frame và đường dẫn JPG (8 camera × 4 ảnh 1920 × 1536 sẽ nặng "
             "khoảng 280 MB mỗi mẫu).",
         ), (), ("src/tagdrive/coc/sample.py: build_c_sample", "src/tagdrive/prep/sample.py: PreparedClip.sample"))),
    Step("3", "Gắn CoC", "Thêm câu CoC, điểm, kết quả người duyệt và action (gia tốc, độ cong 64 × 2) vào mẫu.",
         (Io("mẫu B", "sample_kf"), Io("câu CoC", "coc"), Io("điểm", "validation"), Io("review.yaml", "review")),
         (Io("samples/<t>.npz + .json", "sample_c"),), ("sample_c",), "sample_c",
         how=How((
             "Action: từ quỹ đạo của mẫu, hàm `traj_to_action` của Alpamayo 2 tính 64 cặp (gia tốc m/s², "
             "độ cong 1/m), mỗi 0.1 s. Chưa chuẩn hoá: số liệu chuẩn hoá nằm trong cấu hình checkpoint.",
             "Lý do: câu CoC của VLM (`cot`), nguồn keyframe, điểm 3 lượt.",
             "Kết quả duyệt trong `review.yaml` đi vào `human_review`; câu của VLM không bị thay.",
             "Ghi `samples/<t_us>.npz` (mảng) và `.json` (phần còn lại). Dựng lại mỗi khi chạy pipeline, kể cả "
             "chạy offline không gọi API, nên kết quả duyệt mới cần một lần dựng lại.",
         ), (Param("Không gian action", "=unicycle_accel_curvature", "của Alpamayo 2"),
             Param("Số mốc action", "=64, cách 0.1 s", "")),
             ("src/tagdrive/coc/sample.py: build_c_sample, traj_actions, write_c_sample",))),
    Step("4", "Viết thành hội thoại", "build_conversation của Alpamayo 2.", ("mẫu C",), ("hội thoại + token",),
         (), None, todo=True),
)

NODES: tuple[Node, ...] = (
    Node("raw", "data", "Dữ liệu ban đầu",
         "Thư mục clip VF gốc: ảnh JPG của 8 camera, LiDAR, CSV NAV, IMU và tín hiệu xe.",
         (0, 0), _note("Dữ liệu ban đầu"), "raw", ext_in="xe thu dữ liệu"),
    Node("prep", "process", "Chuẩn hoá dữ liệu",
         "Đưa clip VF thô về một dạng chung: một trục thời gian, chỉ mục ảnh từng camera, "
         "quỹ đạo xe và danh sách đoạn lỗi.", (220, 0), _note("Chuẩn hóa dữ liệu"), steps=PREP),
    Node("clip", "data", "A. Clip chuẩn",
         "Clip đã chuẩn hoá. Mọi quy trình phía sau chỉ đọc từ đây, không đọc clip thô.",
         (440, 0), _note("A. Dữ liệu đã chuẩn hóa"), "clip"),
    Node("a_to_b", "process", "Quy trình A → B",
         "Cắt clip thành nhiều mẫu lái. Mỗi mẫu lấy tại một thời điểm t0: 4 ảnh ngay trước t0 "
         "và quỹ đạo quanh t0, tính theo toạ độ của xe.", (660, 130), _note("Quy trình A -> B"), steps=A_TO_B),
    Node("sample_b", "data", "B. Mẫu data lái",
         "Mẫu lái tại từng t0: 4 ảnh × 8 camera, 16 mốc quỹ đạo quá khứ, 64 mốc tương lai.",
         (880, 130), _note("B. Mẫu data lái"), "sample_b"),
    Node("a_to_c", "process", "Quy trình A → C",
         "Tìm những thời điểm xe vừa ra quyết định lái, rồi nhờ VLM viết cho mỗi thời điểm một câu "
         "giải thích vì sao xe làm vậy (câu CoC). Người duyệt lại từng câu.",
         (660, 0), _note("Quy trình A -> C"), steps=A_TO_C),
    Node("b_to_c", "process", "Quy trình B → C",
         "Ghép câu CoC với mẫu lái lấy tại đúng keyframe của câu đó, thành mẫu C giao cho bên train.",
         (1100, 130), _note("Quy trình B -> C"), steps=B_TO_C),
    Node("sample_c", "data", "C. Mẫu CoC + mẫu lái có giải thích",
         "Mẫu lái kèm câu CoC và kết quả người duyệt. Đây là thứ giao cho bên train.",
         (1100, 0), _note("C. Mẫu CoC + mẫu lái có giải thích"), "sample_c", ext_out="bên train"),
    Node("vqa", "todo", "D. Mẫu hỏi đáp (VQA)", "Chưa làm.", (440, 130)),
    Node("split", "todo", "E. Chia train / test", "Để sau cùng (mentor 18/11).", (1320, 0),
         _note("E. Chia train test")),
)

EDGES: tuple[Edge, ...] = (
    Edge("raw", "prep"), Edge("prep", "clip"), Edge("clip", "a_to_b"), Edge("a_to_b", "sample_b"),
    Edge("clip", "a_to_c"), Edge("a_to_c", "sample_c"), Edge("sample_b", "b_to_c"), Edge("b_to_c", "sample_c"),
    Edge("clip", "vqa", todo=True), Edge("sample_c", "split", todo=True),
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
    "prep.1": "Mỗi cảm biến ghi theo đồng hồ riêng; cần một trục thời gian chung để ghép ảnh, NAV, LiDAR đúng lúc.",
    "prep.2": "Để tìm nhanh ảnh của một camera tại một thời điểm, mà không phải chép hay nén lại ảnh.",
    "prep.3": "Để biết camera, LiDAR, NAV đặt ở đâu trên xe, nhờ đó đổi được giữa ảnh, mặt đường và toạ độ xe.",
    "prep.4": "Quỹ đạo xe (vị trí theo mét + hướng) là thứ model học dự đoán; NAV thô chỉ có lat/lon, góc, giờ GPS.",
    "prep.5": "Để các bước sau tránh lấy mẫu ở chỗ dữ liệu hỏng (mất ảnh, định vị kém).",
    "a_to_b.1": "Mỗi t0 có thể thành một mẫu train; quét dày để lấy được nhiều mẫu từ một clip.",
    "a_to_b.2": "Bỏ những t0 thiếu dữ liệu hoặc chạm chỗ hỏng, để không sinh mẫu thiếu hay sai.",
    "a_to_b.3": "Cố định các thời điểm cần quỹ đạo và ảnh, đúng cấu hình của Alpamayo 2 (1.5 s trước, 6.4 s sau).",
    "a_to_b.4": "NAV ghi ~100 lần/giây, không trùng mốc 0.1 s; cần vị trí và hướng đúng tại từng mốc.",
    "a_to_b.5": "Model học trong hệ toạ độ của chính xe (phía trước, bên trái), không phụ thuộc xe đang ở đâu trên bản đồ.",
    "a_to_b.6": "Cho model thấy cảnh xung quanh ngay trước t0, mà không lộ ảnh của tương lai.",
    "a_to_b.7": "Ảnh lệch mốc vài chục ms; ghi thời điểm thật để khớp ảnh với quỹ đạo.",
    "a_to_b.8": "Để mẫu dùng được ngay với code nạp dữ liệu của Alpamayo, không phải sửa.",
    "a_to_c.0": "Chỉ clip có quyết định lái rõ ràng (vd có xe cắt vào) mới có nguyên nhân để giải thích; clip nhàm chán bỏ qua.",
    "a_to_c.1": "Biết xe mình làm gì và lúc nào (tăng tốc, phanh, rẽ), để tìm các thời điểm xe ra quyết định.",
    "a_to_c.2": "Chọn đúng khoảnh khắc ra quyết định để hỏi VLM \"vì sao\"; mỗi keyframe sau này thành một mẫu C.",
    "a_to_c.3": "VLM cần thấy trước và sau quyết định, kèm số liệu của xe, mới giải thích đúng được.",
    "a_to_c.4": "Viết câu giải thích (CoC) tự động thay cho người viết tay.",
    "a_to_c.5": "VLM có thể bịa; VLM tự chấm lại để có thêm tín hiệu cho người duyệt (không thay người duyệt).",
    "a_to_c.6": "Máy không biết câu đúng hay sai; người xác nhận để dữ liệu train đáng tin.",
    "b_to_c.1": "Gom mọi thông tin của một nhãn (câu, điểm, nguồn) vào một chỗ trước khi ghép với mẫu lái.",
    "b_to_c.2": "Câu CoC giải thích đúng khoảnh khắc keyframe, nên mẫu lái phải lấy đúng tại đó.",
    "b_to_c.3": "Tạo mẫu đủ ba phần cho bên train: thấy gì (ảnh, quỹ đạo), vì sao (CoC), làm gì (action).",
    "b_to_c.4": "Model VLA học từ hội thoại đã tách token; bên train làm khi có tokenizer của model.",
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
    return {"nodes": nodes, "edges": [asdict(e) for e in EDGES]}
