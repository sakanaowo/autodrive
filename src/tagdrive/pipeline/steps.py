"""The pipeline steps as data: one list shared by the code, the output tree, the READMEs, `steps.json` and the slides.

Paths are relative to `data/pipeline/<run-id>/<block>/`; `{clip}` marks a step that writes one sub-dir per clip.
"""

from __future__ import annotations

from dataclasses import dataclass

MODES = ("full", "smoke")

# how a step's output got into a run (run.yaml): run by the code, reused from an earlier output, or skipped
RUN, REUSE, SKIPPED = "run", "reuse", "skipped"
HOW = (RUN, REUSE, SKIPPED)
HOW_VI = {RUN: "chạy", REUSE: "dùng lại", SKIPPED: "bỏ qua"}

# what makes a step costly to run again; costly steps are usually reused
TRAIN, API, HUMAN = "train trên GPU", "gọi API OpenAI (tốn tiền)", "người làm"

BLOCKS = {
    "preprocess": "Tiền xử lý",
    "phase1": "Phase 1: học lái",
    "phase2": "Phase 2: học giải thích",
}


@dataclass(frozen=True)
class Step:
    id: str
    block: str
    path: str
    title: str
    does: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    view: tuple[str, ...] = ()  # glob patterns of files to look at, relative to the step (or clip) dir
    needs: tuple[str, ...] = ()  # ids of the steps whose output this one reads
    modes: tuple[str, ...] = MODES
    cost: str = ""  # empty = cheap, run again freely
    human: tuple[str, ...] = ()  # files / dirs a person writes; code never overwrites them

    @property
    def per_clip(self) -> bool:
        return "{clip}" in self.path

    @property
    def home(self) -> str:
        """Dir of the step's README, relative to the run: the path up to `{clip}`."""
        return f"{self.block}/{self.path.split('{clip}')[0]}".rstrip("/")


STEPS: tuple[Step, ...] = (
    Step(
        "T1", "preprocess", "01_standard_clip/{clip}", "Clip chuẩn",
        "chỉ mục JPG theo camera, egomotion 3D từ NAV theo `GPSTime`, calibration, đánh giá chất lượng",
        ("`raw/<clip>`: JPG 8 camera, NAV, calibration", "`configs/prep.yaml`"),
        ("meta.json", "camera/*.timestamps.parquet", "egomotion.parquet", "calibration.json", "quality.json"),
        view=("checks/checks.json", "checks/sample_*.png", "checks/frames_*.png", "checks/calib_*.jpg"),
    ),
    Step(
        "T2", "preprocess", "02_meta_action/{clip}", "Meta-action",
        "hành vi của ego (dọc, ngang; chưa có làn), suy ra bằng luật trên quỹ đạo",
        ("egomotion của T1",),
        ("tags.jsonl", "ego.csv"),
        view=("ego.png",), needs=("T1",),
    ),
    Step(
        "T3", "preprocess", "03_scenario_tagger/{clip}/cut_in", "Tagger tình huống: cut-in",
        "tagger tình huống, hiện chỉ có cut-in: detection (YOLO11s) + tracking (ByteTrack) + luật làn ego theo mét",
        ("`raw/<clip>`: `CAM_P_F`, LiDAR, calibration", "`configs/cut_in.yaml`", "weights YOLO11s"),
        ("tags.jsonl", "tracks.csv", "lane.csv", "run.yaml"),
        view=("lateral.png", "annotated.mp4"),
    ),
    Step(
        "T3e", "preprocess", "03_scenario_tagger/eval", "Đánh giá tagger tình huống",
        "so tag cut-in với nhãn người: TP / FP / FN, tIoU, lệch start / end",
        ("`tags.jsonl` của T3", "nhãn cut-in do người gán (`human_labels/`)"),
        ("results.json", "human_labels/<clip>.yaml", "label_videos/<clip>.mp4"),
        view=("results.json", "label_videos/*.mp4"), needs=("T3",), human=("human_labels",),
    ),
    Step(
        "T4", "preprocess", "04_split", "Chia tập",
        "gom clip theo ô lưới toạ độ (tạm 2 km), gán cả ô vào train / val / test; tra offline",
        ("`meta.json` của T1, mọi clip",),
        ("split.json",),
        view=("split.json",), needs=("T1",), modes=("full",),
    ),
    Step(
        "P1.1", "phase1", "01_samples", "Mẫu lái",
        "cắt mẫu theo t0: 8 camera × 4 ảnh (chỉ mục JPG), quỹ đạo quá khứ / tương lai, mã hoá 45 + 128 token",
        ("clip chuẩn T1, mọi clip",),
        ("samples.jsonl", "arrays/<clip>/<t0>.npz", "dataset.json", "checks.json"),
        view=("checks.json",), needs=("T1",),
    ),
    Step(
        "P1.2", "phase1", "02_conversation", "Hội thoại và token của một mẫu",
        "kiểm cấu trúc mọi mẫu rồi dựng hội thoại và collate một mẫu minh hoạ",
        ("mẫu của P1.1", "processor Qwen3-VL-8B (`data/hf`)"),
        ("*_conversation.txt", "*_tokens.txt", "*_input.png", "*_answer.png", "sample_validation.json"),
        view=("*_input.png", "*_answer.png", "*_conversation.txt", "*_tokens.txt"), needs=("P1.1",),
    ),
    Step(
        "P1.3", "phase1", "03_train_vlm", "Stage 1: train VLM",
        "VLM học viết 128 token quỹ đạo tương lai",
        ("mẫu P1.1: tập con (smoke) hoặc chia theo vùng (full)", "Qwen3-VL-8B"),
        ("samples.txt", "loss.csv", "adapter/ (smoke) hoặc checkpoint/ (full)", "training.json"),
        view=("loss.csv",), needs=("P1.1",), cost=TRAIN,
    ),
    Step(
        "P1.4", "phase1", "04_train_expert", "Stage 2: train action expert",
        "action expert học bằng flow matching, VLM đóng băng",
        ("model của P1.3", "mẫu của P1.1"),
        ("loss.csv", "expert/", "predictions.npz", "errors.json", "training.json"),
        view=("errors.json", "loss.csv"), needs=("P1.3", "P1.1"), cost=TRAIN,
    ),
    Step(
        "P1.5", "phase1", "05_results", "Kết quả phase 1",
        "vẽ loss; quỹ đạo thật, quỹ đạo của expert, quỹ đạo giải mã từ token của VLM",
        ("P1.3", "P1.4"),
        ("loss.png", "trajectories.png"),
        view=("loss.png", "trajectories.png"), needs=("P1.3", "P1.4"),
    ),
    Step(
        "P2.1", "phase2", "01_keyframes/{clip}", "Keyframe",
        "ứng viên từ đầu đoạn meta-action ≥ 1 s và mốc start cut-in; lọc theo cửa sổ 2 s trước / 6 s sau; "
        "gộp ứng viên cách nhau < 0.5 s",
        ("clip chuẩn T1", "meta-action T2", "tag cut-in T3", "`configs/coc.yaml`"),
        ("keyframes.json",),
        view=("keyframes.png",), needs=("T1", "T2", "T3"),
    ),
    Step(
        "P2.2", "phase2", "02_coc_vlm", "VLM viết CoC",
        "VLM (`gpt-6.1-terra`) viết Chain of Causation có cấu trúc: quyết định lái + thành phần quan trọng",
        ("keyframe P2.1", "16 ảnh `CAM_P_F` (2 Hz)", "meta-action dạng chữ", "prompt CoC có cấu trúc"),
        ("<clip>/cot_<t>.yaml", "usage.jsonl", "run.yaml"),
        view=("*/cot_*.yaml", "run.yaml"), needs=("T1", "T2", "P2.1"), cost=API,
    ),
    Step(
        "P2.3", "phase2", "03_vlm_validation", "VLM tự kiểm tra",
        "VLM kiểm tra câu CoC qua 3 lượt: bằng chứng, hành vi, nhân quả",
        ("câu CoC của P2.2", "cùng bộ ảnh"),
        ("coc_eval_stage1_evidence.json(l)", "coc_eval_stage2_behavior.json(l)", "coc_eval_stage3_causal.json(l)",
         "usage.jsonl"),
        view=("coc_eval_stage*.json",), needs=("T1", "P2.2"), cost=API,
    ),
    Step(
        "P2.4", "phase2", "04_human_review", "Người duyệt",
        "người duyệt từng câu: `ok` / `wrong` / `unsure`, câu sửa nếu có; code chỉ tạo khung, không ghi đè",
        ("câu CoC của P2.2", "điểm tự kiểm của P2.3"),
        ("review.yaml",),
        view=("review.yaml",), needs=("P2.2", "P2.3"), cost=HUMAN, human=("review.yaml",),
    ),
    Step(
        "P2.5", "phase2", "05_samples", "Mẫu giải thích",
        "chọn câu train (câu người sửa > câu VLM được duyệt `ok`), ghép với trường của mẫu lái",
        ("câu CoC P2.2", "kết quả duyệt P2.4", "clip chuẩn T1"),
        ("samples.jsonl", "arrays/", "dataset.json", "checks.json"),
        view=("checks.json",), needs=("T1", "P2.2", "P2.4"),
    ),
    Step(
        "P2.6", "phase2", "06_train", "Train phase 2",
        "model viết câu CoC rồi 128 token quỹ đạo; loss CE trên cả câu và quỹ đạo",
        ("mẫu P2.5: tập con (smoke) hoặc chia theo vùng (full)", "model phase 1 (P1.3) qua `--init-from`"),
        ("samples.txt", "loss.csv", "adapter/ (smoke) hoặc checkpoint/ (full)", "generations.json",
         "predictions.npz", "training.json"),
        view=("generations.json",), needs=("P2.5", "P1.3"), cost=TRAIN,
    ),
    Step(
        "P2.7", "phase2", "07_results", "Kết quả phase 2",
        "vẽ loss; câu và quỹ đạo trước / sau train",
        ("P2.6",),
        ("loss.png", "answers.png"),
        view=("loss.png", "answers.png"), needs=("P2.6",),
    ),
)

TRAINING = frozenset({"T4", "P1.3", "P1.4", "P1.5", "P2.6", "P2.7"})

BY_ID = {s.id: s for s in STEPS}


def step(step_id: str) -> Step:
    try:
        return BY_ID[step_id]
    except KeyError:
        raise KeyError(f"unknown step {step_id!r}; known: {', '.join(BY_ID)}") from None
