"""One pipeline run: `data/pipeline/<run-id>/` with `run.yaml` (mode, clips, where each step's output came from),
`steps.json` (the step table, machine-readable) and a generated `README.md` per step, readable in VS Code.

Run id: `<date>_<mode>` plus `_b`, `_c`, ... for later runs of the same day and mode.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
from dataclasses import asdict
from pathlib import Path

import yaml

from tagdrive.fileio import write_atomic
from tagdrive.pipeline.steps import BLOCKS, HOW, HOW_VI, MODES, REUSE, SKIPPED, STEPS, Step, step

RUN_ID = re.compile(r"^(\d{4}-\d{2}-\d{2})_(full|smoke)(?:_([b-z]))?$")
VIEW_IMAGES = (".png", ".jpg", ".jpeg", ".gif", ".svg")
STEPS_FORMAT = 1


class StepExists(FileExistsError):
    """The step's output dir already has files and `overwrite` was not given."""


class HumanFile(PermissionError):
    """A file written by a person; code never overwrites it."""


def default_data_root() -> Path:
    """`VF/data`, or `$TAGDRIVE_DATA`."""
    env = os.environ.get("TAGDRIVE_DATA")
    return Path(env) if env else Path(__file__).resolve().parents[4] / "data"


def git_commit() -> str:
    root = Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_run_id(run_id: str) -> tuple[str, str]:
    """-> (date, mode)."""
    m = RUN_ID.match(run_id)
    if not m:
        raise ValueError(f"run id {run_id!r} is not <YYYY-MM-DD>_<full|smoke>[_b.._z]")
    dt.date.fromisoformat(m.group(1))
    return m.group(1), m.group(2)


def next_run_id(data_root: Path, date: str, mode: str) -> str:
    """First free id for that date and mode: `<date>_<mode>`, then `_b`, `_c`, ..."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")
    base = f"{date}_{mode}"
    parse_run_id(base)
    for suffix in [""] + [f"_{c}" for c in "bcdefghijklmnopqrstuvwxyz"]:
        if not (data_root / "pipeline" / (base + suffix)).exists():
            return base + suffix
    raise ValueError(f"no free run id left for {base}")


def open_run(data_root: Path, run_id: str, clips: list[str] | None = None) -> "Run":
    """The run; a new one gets `clips`, or else every clip folder in data/raw."""
    if clips is None and not (data_root / "pipeline" / run_id / "run.yaml").exists():
        clips = sorted(p.name for p in (data_root / "raw").iterdir() if p.is_dir())
    return Run.open(data_root, run_id, clips)


def clip_label(clip_id: str) -> str:
    """`20260303_0900_VF6_01_...` -> `03/03`."""
    d = clip_id.split("_", 1)[0]
    return f"{d[6:8]}/{d[4:6]}" if len(d) == 8 and d.isdigit() else clip_id


def _natural(p: Path):
    """`sample_3.0s.png` before `sample_10.0s.png`."""
    return [(0, float(x), "") if re.fullmatch(r"\d+(?:\.\d+)?", x) else (1, 0.0, x)
            for x in re.split(r"(\d+(?:\.\d+)?)", p.name) if x]


class Run:
    def __init__(self, data_root: Path, run_id: str):
        self.date, self.mode = parse_run_id(run_id)
        self.data_root = Path(data_root)
        self.run_id = run_id
        self.path = self.data_root / "pipeline" / run_id

    # ---- create / load -------------------------------------------------------------------------------------
    @classmethod
    def open(cls, data_root: Path, run_id: str, clips: list[str] | None = None) -> "Run":
        """Load the run, or create it when `clips` is given. Steps not run in this mode are recorded as skipped."""
        run = cls(data_root, run_id)
        if run.yaml_path.exists():
            if clips is not None and sorted(clips) != run.clips:
                raise ValueError(f"run {run_id} has clips {run.clips}, not {sorted(clips)}")
            return run
        if clips is None:
            raise FileNotFoundError(f"no run at {run.path}; give clips to create it")
        missing = [c for c in clips if not run.raw(c).is_dir()]
        if missing:
            raise FileNotFoundError(f"raw clip(s) not found under {run.data_root / 'raw'}: {missing}")
        run.path.mkdir(parents=True, exist_ok=True)
        rec = {
            "run_id": run_id,
            "mode": run.mode,
            "clips": sorted(clips),
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "tagdrive_commit": git_commit(),
            "steps": {},
        }
        for s in STEPS:
            if run.mode not in s.modes:
                rec["steps"][s.id] = {"how": SKIPPED, "note": f"chỉ chạy ở mode {', '.join(s.modes)}"}
        run._save(rec)
        return run

    @property
    def yaml_path(self) -> Path:
        return self.path / "run.yaml"

    @property
    def record(self) -> dict:
        return yaml.safe_load(self.yaml_path.read_text())

    @property
    def clips(self) -> list[str]:
        return self.record["clips"]

    def _save(self, rec: dict) -> None:
        write_atomic(self.yaml_path, yaml.safe_dump(rec, sort_keys=False, allow_unicode=True))
        self.write_steps_json()
        self.write_readmes(rec)

    # ---- paths ---------------------------------------------------------------------------------------------
    def raw(self, clip: str) -> Path:
        return self.data_root / "raw" / clip

    def step_dir(self, step_id: str, clip: str | None = None) -> Path:
        s = step(step_id)
        if s.per_clip != (clip is not None):
            raise ValueError(f"step {step_id} {'needs' if s.per_clip else 'takes no'} clip")
        return self.path / s.block / s.path.format(clip=clip)

    def in_mode(self, step_id: str) -> bool:
        return self.mode in step(step_id).modes

    def step_output_entries(self, step_id: str, clip: str | None = None) -> list[str]:
        """Names of existing outputs that require overwrite, excluding human files and the README."""
        out = self.step_dir(step_id, clip)
        if not out.is_dir():
            return []
        human = step(step_id).human
        return [p.name for p in out.iterdir() if p.name != "README.md" and p.name not in human]

    def prepare(self, step_id: str, clip: str | None = None, overwrite: bool = False) -> Path:
        """Create the step's output dir. Refuses a dir that already has output unless `overwrite`;
        human files are left alone either way (writers check them with `guard`)."""
        if not self.in_mode(step_id):
            raise ValueError(f"step {step_id} does not run in mode {self.mode}")
        out = self.step_dir(step_id, clip)
        if not overwrite:
            existing = self.step_output_entries(step_id, clip)
            if existing:
                raise StepExists(f"{out} already has output ({', '.join(sorted(existing)[:5])}); use overwrite")
        out.mkdir(parents=True, exist_ok=True)
        return out

    def guard(self, step_id: str, path: Path) -> Path:
        """Raise when `path` is an existing human file of the step; else return it."""
        s = step(step_id)
        home = self.path / s.home
        rel = Path(os.path.relpath(path, home))
        if path.exists() and any(rel.parts[: len(Path(h).parts)] == Path(h).parts for h in s.human):
            raise HumanFile(f"{path} is written by a person; code does not overwrite it")
        return path

    # ---- provenance ----------------------------------------------------------------------------------------
    def record_step(self, step_id: str, how: str, *, source: str | None = None, date: str | None = None,
                    note: str | None = None, mode: str | None = None) -> None:
        """Write where the step's output came from into run.yaml, then regenerate the READMEs."""
        if how not in HOW:
            raise ValueError(f"how {how!r} not in {HOW}")
        if how != SKIPPED and not self.in_mode(step_id):
            raise ValueError(f"step {step_id} does not run in mode {self.mode}")
        if how == REUSE and not source:
            raise ValueError("a reused step needs its source")
        if mode is not None and mode not in MODES:
            raise ValueError(f"mode {mode!r} not in {MODES}")
        now = dt.datetime.now()
        entry = {"how": how, "date": date or now.date().isoformat(),
                 "recorded_at": now.isoformat(timespec="microseconds")}
        if how != REUSE:
            entry["commit"] = git_commit()
        if source:
            entry["source"] = source
        if mode is not None:
            entry["mode"] = mode
        if note:
            entry["note"] = note
        rec = self.record
        rec["steps"][step_id] = entry
        self._save(rec)

    # ---- steps.json and READMEs ----------------------------------------------------------------------------
    def write_steps_json(self) -> None:
        doc = {
            "format": STEPS_FORMAT,
            "blocks": [{"id": b, "title": t} for b, t in BLOCKS.items()],
            "steps": [{**asdict(s), "per_clip": s.per_clip, "home": s.home} for s in STEPS],
        }
        (self.path / "steps.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")

    def write_readmes(self, rec: dict | None = None) -> None:
        rec = rec or self.record
        (self.path / "README.md").write_text(self._run_readme(rec))
        for s in (s for s in STEPS if self.mode in s.modes):
            home = self.path / s.home
            home.mkdir(parents=True, exist_ok=True)
            (home / "README.md").write_text(self._step_readme(s, rec))

    def _status(self, step_id: str, rec: dict) -> str:
        e = rec["steps"].get(step_id)
        if not e:
            return "chưa có"
        text = HOW_VI[e["how"]]
        if e.get("date") and e["how"] != SKIPPED:
            text += f" {e['date']}"
        if e.get("source"):
            text += f", từ `{e['source']}`"
        if e.get("mode"):
            text += f", mode `{e['mode']}`"
        if e.get("note"):
            text += f" ({e['note']})"
        return text

    def _run_readme(self, rec: dict) -> str:
        clips = ", ".join(f"{clip_label(c)} (`{c}`)" for c in rec["clips"])
        lines = [
            f"# Run `{self.run_id}`",
            "",
            f"- Clip: {clips}",
            f"- Tạo lúc {rec['created']}, commit tagdrive `{rec['tagdrive_commit']}`",
            "- File sinh tự động từ `run.yaml` và `steps.json`, không sửa tay",
            "",
            "Đọc từ trên xuống. Mỗi bước có README riêng: input, làm gì, output, file để xem.",
        ]
        for block, title in BLOCKS.items():
            lines += ["", f"## {title}", "", "| # | Bước | Làm gì | Nguồn gốc |", "| --- | --- | --- | --- |"]
            for s in (s for s in STEPS if s.block == block):
                name = f"[{s.title}]({s.home}/README.md)" if self.mode in s.modes else s.title
                lines.append(f"| {s.id} | {name} | {s.does} | {self._status(s.id, rec)} |")
        return "\n".join(lines) + "\n"

    def _step_readme(self, s: Step, rec: dict) -> str:
        home = self.path / s.home
        up = os.path.relpath(self.path / "README.md", home)
        lines = [f"# {s.id}. {s.title}", "", f"[Về run `{self.run_id}`]({up})", "", f"**Làm gì:** {s.does}", ""]
        if s.needs:
            links = ", ".join(f"[{n}. {step(n).title}]({os.path.relpath(self.path / step(n).home, home)}/README.md)"
                              for n in s.needs)
            lines += [f"**Đọc output của:** {links}", ""]
        lines += ["**Input:**", *[f"- {i}" for i in s.inputs], "", "**Output:**"]
        if s.per_clip:
            lines.append(f"- mỗi clip một thư mục `<clip>{s.path.split('{clip}', 1)[1]}/`, trong đó:")
        for o in s.outputs:
            tag = " (người viết, code không ghi đè)" if any(o.startswith(h) for h in s.human) else ""
            lines.append(f"{'  ' if s.per_clip else ''}- `{o}`{tag}")
        lines += ["", f"**Nguồn gốc:** {self._status(s.id, rec)}", ""]
        if s.cost:
            lines += [f"**Tốn kém:** {s.cost}; thường dùng lại kết quả cũ thay vì chạy lại", ""]
        lines += ["## Xem", ""]
        lines += self._view(s, rec, home)
        return "\n".join(lines) + "\n"

    def _view(self, s: Step, rec: dict, home: Path) -> list[str]:
        dirs = [(clip_label(c), self.step_dir(s.id, c)) for c in rec["clips"]] if s.per_clip else [(None, home)]
        lines = []
        for label, d in dirs:
            files = []
            for pat in s.view:  # in the declared order; times inside a group in numeric order
                files += sorted((p for p in d.glob(pat) if p.is_file() and p not in files), key=_natural)
            if label:
                lines += [f"### Clip {label}", ""]
            if not files:
                lines += ["(chưa có)", ""]
                continue
            for p in files:
                rel = os.path.relpath(p, home)
                lines.append(f"![{p.name}]({rel})" if p.suffix.lower() in VIEW_IMAGES else f"- [{p.name}]({rel})")
            lines.append("")
        return lines
