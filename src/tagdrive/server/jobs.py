"""Run pipeline steps from the web: one job at a time, each an entry script in a subprocess.

The server holds no processing logic: a job is `scripts/{preprocess,phase1,phase2}.py` run with the given python, so a
result equals the command-line result. Job state is a file under `<run>/.web/jobs/` (survives a page reload and a
server restart); the paid steps P2.2 and P2.3 start only after a cost estimate for exactly the current keyframes
was confirmed with its total.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from tagdrive.fileio import write_atomic
from tagdrive.pipeline import Run
from tagdrive.pipeline.phase2 import keyframes_hash
from tagdrive.pipeline.report import node_status, phase2_review_blocked
from tagdrive.pipeline.run import next_run_id
from tagdrive.pipeline.steps import STEPS

from .clips import raw_clips
from .paths import get_run

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "scripts"
JOB_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
# step id (lower case, as the scripts take it) -> script; training steps and the paid steps are not here
FREE_STEPS = {
    "t1": "preprocess", "t2": "preprocess", "t3": "preprocess", "t3e": "preprocess",
    "p1.1": "phase1", "p1.2": "phase1", "p2.1": "phase2", "p2.4": "phase2", "p2.5": "phase2",
}
API_STEPS = ("p2.2", "p2.3")
ORDER = {s.id.lower(): i for i, s in enumerate(STEPS)}
REAL_ID = {s.id.lower(): s.id for s in STEPS}
ESTIMATE_TIMEOUT_S = 900


class JobBusy(RuntimeError):
    """Another job is running."""


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def list_jobs(run_dir: Path) -> list[dict]:
    """Read the saved job states for one run, ordered by most recent write."""
    jobs = []
    for path in (run_dir / ".web" / "jobs").glob("*.json"):
        try:
            modified_ns = path.stat().st_mtime_ns
            job = _read(path)
        except (OSError, ValueError, RecursionError):
            continue
        if isinstance(job, dict) and job.get("status") in ("running", "done", "failed"):
            jobs.append((modified_ns, path.name, job))
    return [job for _, _, job in sorted(jobs, reverse=True)]


class JobRunner:
    """Runs one job at a time; `argv` is what follows the python executable (a list of such lists = run in turn)."""

    def __init__(self, data_root: Path, python: str = sys.executable):
        self.data_root = Path(data_root)
        self.python = python
        self._lock = threading.Lock()
        self._current: str | None = None
        self._threads: list[threading.Thread] = []
        self._own: set[str] = set()  # jobs started by this object (their thread keeps the state)
        self._mark_dead_jobs()

    # ---- files ---------------------------------------------------------------------------------------------
    def _jobs_dir(self, run_id: str) -> Path:
        return self.data_root / "pipeline" / run_id / ".web" / "jobs"

    def _state_path(self, job_id: str) -> Path | None:
        for p in (self.data_root / "pipeline").glob(f"*/.web/jobs/{job_id}.json"):
            return p
        return None

    def _write(self, job: dict) -> None:
        d = self._jobs_dir(job["run_id"])
        d.mkdir(parents=True, exist_ok=True)
        write_atomic(d / f"{job['job_id']}.json", json.dumps(job, indent=1, ensure_ascii=False) + "\n")

    def _mark_dead_jobs(self) -> None:
        """After a restart a job still `running` whose process is gone cannot finish: mark it failed."""
        for p in (self.data_root / "pipeline").glob("*/.web/jobs/*.json"):
            job = _read(p)
            if job["status"] == "running" and not _pid_alive(job.get("pid")):
                job.update(status="failed", ended=_now())
                self._write(job)
            elif job["status"] == "running":
                self._current = job["job_id"]  # an orphan of the last server: still counts as busy

    # ---- public --------------------------------------------------------------------------------------------
    def start(self, run_id: str, argv: list, steps: list[str] | None = None) -> dict:
        commands = argv if argv and isinstance(argv[0], list) else [argv]
        with self._lock:
            if self.current() is not None:
                raise JobBusy("đang có một việc chạy")
            started = dt.datetime.now()
            job_id = f"{started:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
            job = {"job_id": job_id, "run_id": run_id, "argv": argv, "steps": steps or [], "status": "running",
                   "returncode": None, "started": started.isoformat(timespec="microseconds"),
                   "ended": None, "pid": None}
            self._write(job)
            self._current = job_id
            self._own.add(job_id)
        t = threading.Thread(target=self._run, args=(job, commands), daemon=True)
        self._threads.append(t)
        t.start()
        return dict(job)

    def current(self) -> dict | None:
        """The running job, else None."""
        job_id = self._current
        if job_id is None:
            return None
        if job_id.startswith("claim-"):
            return {"job_id": job_id, "run_id": None, "steps": [], "status": "running"}
        path = self._state_path(job_id)
        if path is None:
            self._current = None
            return None
        job = _read(path)
        if job["status"] == "running" and job_id not in self._own and not _pid_alive(job.get("pid")):
            job.update(status="failed", ended=_now())  # an orphan of an earlier server whose process is gone
            self._write(job)
        if job["status"] != "running":
            self._current = None
            return None
        return job

    def get(self, job_id: str) -> dict | None:
        path = self._state_path(job_id) if JOB_ID.match(job_id) else None
        return _read(path) if path else None

    def log(self, job_id: str, since: int = 0) -> list[str]:
        """Lines of the job's log from line `since` on."""
        path = self._state_path(job_id) if JOB_ID.match(job_id) else None
        log = path.with_suffix(".log") if path else None
        if not log or not log.is_file():
            return []
        text = log.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        if lines and not text.endswith("\n") and _read(path)["status"] == "running":
            lines.pop()  # the last line is not finished: send it when it is
        return lines[max(since, 0):]

    def claim(self, run_id: str, label: str) -> str:
        """Take the one job slot for work done outside a job (the estimate); `release` gives it back."""
        with self._lock:
            if self.current() is not None:
                raise JobBusy("đang có một việc chạy")
            self._current = f"claim-{label}"
            return self._current

    def release(self, token: str) -> None:
        with self._lock:
            if self._current == token:
                self._current = None

    def wait(self, timeout: float = 30.0) -> None:
        """Block until the running job is over (tests)."""
        for t in list(self._threads):
            t.join(timeout)

    # ---- the worker ----------------------------------------------------------------------------------------
    def _run(self, job: dict, commands: list[list[str]]) -> None:
        log_path = self._jobs_dir(job["run_id"]) / f"{job['job_id']}.log"
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        rc: int | None = None
        try:
            rc = 0
            with log_path.open("ab") as log:
                for cmd in commands:
                    log.write(f"$ {' '.join(map(str, cmd))}\n".encode())
                    log.flush()
                    proc = subprocess.Popen([self.python, *map(str, cmd)], cwd=REPO_ROOT, stdout=log,
                                            stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL)
                    job["pid"] = proc.pid
                    self._write(job)
                    rc = proc.wait()
                    if rc != 0:
                        break
        except Exception as e:  # whatever happens, the job ends and the slot is released
            rc = None
            with log_path.open("ab") as log:
                log.write(f"\nkhông chạy được: {e}\n".encode())
        finally:
            job.update(status="done" if rc == 0 else "failed", returncode=rc, ended=_now())
            try:
                self._write(job)
            finally:
                self._current = None


# ---- argv --------------------------------------------------------------------------------------------------
def build_commands(run: Run, steps: list[str], *, overwrite: bool = False, sample: str | None = None,
                   api: bool = False) -> list[list[str]]:
    """Entry-script command lines (after the python executable) for `steps`, grouped by script in pipeline order."""
    by_script: dict[str, list[str]] = {}
    for s in sorted(set(steps), key=lambda x: ORDER[x]):
        by_script.setdefault(FREE_STEPS.get(s, "phase2"), []).append(s)
    commands = []
    for script, names in by_script.items():
        cmd = [str(SCRIPTS / f"{script}.py"), *names, "--run", run.run_id, "--data", str(run.data_root)]
        if overwrite:
            cmd.append("--overwrite")
        if sample and "p1.2" in names:
            cmd += ["--sample", sample]
        if api:
            cmd.append("--api")
        commands.append(cmd)
    return commands


def _api_key_present() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def has_api_key() -> bool:
    return _api_key_present()


def _check_steps(run: Run, steps: list[str], allowed) -> list[str]:
    if not steps:
        raise HTTPException(400, "chưa chọn bước nào")
    steps = [s.lower() for s in steps]
    for s in steps:
        if s not in ORDER:
            raise HTTPException(400, f"không có bước {s}")
        if s not in allowed:
            raise HTTPException(400, f"bước {s} không chạy được từ web")
        if not run.in_mode(REAL_ID[s]):
            raise HTTPException(400, f"bước {s} không chạy ở mode {run.mode}")
    return steps


router = APIRouter(prefix="/api")


class NewRun(BaseModel):
    clips: list[str]


class FreeJob(BaseModel):
    steps: list[str]
    overwrite: bool = False
    sample: str | None = None


class ApiJob(BaseModel):
    steps: list[str]
    confirm_total_usd: float
    overwrite: bool = False


def _runner(request: Request) -> JobRunner:
    return request.app.state.jobs


def _start(request: Request, run: Run, commands: list[list[str]], steps: list[str]) -> dict:
    try:
        return _runner(request).start(run.run_id, commands, steps)
    except JobBusy as e:
        raise HTTPException(409, str(e)) from None


@router.post("/runs")
def create_run(request: Request, body: NewRun) -> dict:
    root = request.app.state.data_root
    if not body.clips:
        raise HTTPException(422, "chưa chọn clip nào")
    have = set(raw_clips(root))
    absent = sorted(set(body.clips) - have)
    if absent:
        raise HTTPException(422, f"không có clip trong data/raw: {', '.join(absent)}")
    run_id = next_run_id(root, dt.date.today().isoformat(), "full")
    run = Run.open(root, run_id, sorted(set(body.clips)))
    return {"run_id": run.run_id, "mode": run.mode, "clips": run.clips}


@router.post("/runs/{run_id}/jobs")
def start_job(request: Request, run_id: str, body: FreeJob) -> dict:
    run = get_run(request, run_id)
    steps = _check_steps(run, body.steps, FREE_STEPS)
    if "p2.4" in steps:
        status = node_status(run, "P2.3", list_jobs(run.path), run.record.get("steps"))
        if phase2_review_blocked(run, status):
            language = request.headers.get("accept-language", "").partition(",")[0].lower()
            message = ("Run Auto-label validation before human review." if language.startswith("en")
                       else "Chạy Kiểm định nhãn tự động trước khi duyệt.")
            raise HTTPException(409, {"code": "phase2_validation_required", "message": message})
    sample = body.sample
    if sample is not None:
        clip, _, t0 = sample.rpartition(":")
        try:
            float(t0)
        except ValueError:
            clip = ""
        if clip not in run.clips:
            raise HTTPException(422, "sample phải dạng <clip>:<t0 giây> với clip của run")
    return _start(request, run, build_commands(run, steps, overwrite=body.overwrite, sample=sample), steps)


@router.post("/runs/{run_id}/estimate")
def estimate(request: Request, run_id: str) -> dict:
    run = get_run(request, run_id)
    runner = _runner(request)
    try:
        token = runner.claim(run.run_id, "estimate")
    except JobBusy as e:
        raise HTTPException(409, str(e)) from None
    try:
        return _estimate(run, runner)
    finally:
        runner.release(token)


def _estimate(run: Run, runner: JobRunner) -> dict:
    out = run.path / ".web" / "estimate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    cmd = [runner.python, str(SCRIPTS / "phase2.py"), "p2.2", "--run", run.run_id, "--data", str(run.data_root),
           "--estimate-json", str(out)]
    try:
        r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=ESTIMATE_TIMEOUT_S,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise HTTPException(400, "ước tính quá lâu") from None
    if r.returncode != 0 or not out.is_file():
        raise HTTPException(400, "không ước tính được: " + (r.stderr.strip().splitlines() or ["lỗi"])[-1])
    return json.loads(out.read_text(encoding="utf-8"))


def api_refusal(run: Run, confirm_total_usd: float) -> str | None:
    """Why the paid steps may not start now, or None when they may."""
    if not _api_key_present():
        return "Chưa có OPENAI_API_KEY"
    path = run.path / ".web" / "estimate.json"
    if not path.is_file():
        return "Chưa có ước tính chi phí cho run này"
    try:
        est = json.loads(path.read_text(encoding="utf-8"))
        current = keyframes_hash(run)
    except (OSError, ValueError, FileNotFoundError) as e:
        return f"Không đọc được ước tính hay keyframe: {e}"
    if est.get("run_id") != run.run_id or est.get("keyframes_hash") != current:
        return "Ước tính đã cũ: keyframe đã đổi, hãy ước tính lại"
    total = est.get("total_usd")
    if total is None or any(r.get("cost_usd") is None for r in est.get("rows", [])):
        return "Không biết chi phí của một số keyframe, nên không thể xác nhận"
    if not math.isclose(float(confirm_total_usd), float(total), rel_tol=1e-9, abs_tol=1e-12):
        return f"Tổng xác nhận {confirm_total_usd} khác tổng ước tính {total}"
    return None


@router.post("/runs/{run_id}/jobs/api")
def start_api_job(request: Request, run_id: str, body: ApiJob) -> dict:
    run = get_run(request, run_id)
    steps = _check_steps(run, body.steps, API_STEPS)
    reason = api_refusal(run, body.confirm_total_usd)
    if reason:
        raise HTTPException(400, reason)
    return _start(request, run, build_commands(run, steps, overwrite=body.overwrite, api=True), steps)


@router.get("/runs/{run_id}/jobs")
def run_jobs(request: Request, run_id: str, step: str) -> list[dict]:
    run = get_run(request, run_id)
    step_key = step.lower()
    return [
        job for job in list_jobs(run.path)
        if isinstance(job.get("steps"), list)
        and any(isinstance(step_id, str) and step_id.lower() == step_key for step_id in job["steps"])
    ]


@router.get("/jobs/current")
def current_job(request: Request) -> dict | None:
    return _runner(request).current()


@router.get("/jobs/{job_id}/log")
def job_log(request: Request, job_id: str, since: int = Query(0, ge=0)) -> dict:
    runner = _runner(request)
    job = runner.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    lines = runner.log(job_id, since)
    return {"lines": lines, "next": since + len(lines), "status": job["status"], "returncode": job["returncode"],
            "run_id": job["run_id"]}
