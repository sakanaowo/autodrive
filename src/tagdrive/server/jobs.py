"""Background jobs started from the UI: one worker thread, state kept in memory. The queue feature
replaces this with a persistent queue; the job dict stays the same."""

from __future__ import annotations

import datetime as dt
import threading
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable

from .catalog import Catalog, NotFound
from .data import coc_config


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


class Jobs:
    def __init__(self):
        self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ui-job")
        self._jobs: dict[str, dict] = {}
        self._futures: dict[str, Future] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, fn: Callable, *args) -> str:
        """Run `fn(progress, *args)`; `progress(done, total)` updates the job."""
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "kind": kind, "state": "queued", "progress": None, "result": None, "error": None,
               "created": _now(), "finished": None}

        def progress(done: int, total: int):
            job["progress"] = [done, total]

        def run():
            job["state"] = "running"
            try:
                job["result"] = fn(progress, *args)
                job["state"] = "done"
            except Exception as e:  # recorded for the UI, not raised in the worker
                job["error"] = f"{type(e).__name__}: {e}"
                job["trace"] = traceback.format_exc()
                job["state"] = "error"
            job["finished"] = _now()

        with self._lock:
            self._jobs[jid] = job
            self._futures[jid] = self._ex.submit(run)
        return jid

    def get(self, jid: str) -> dict:
        with self._lock:
            if jid not in self._jobs:
                raise NotFound(f"job {jid}")
            return {k: v for k, v in self._jobs[jid].items() if k != "trace"}

    def wait(self, jid: str, timeout: float | None = None) -> dict:
        self.get(jid)
        self._futures[jid].result(timeout)
        return self.get(jid)


def rebuild_run(progress: Callable[[int, int], None], cat: Catalog, run: str) -> dict:
    """Rebuild the C samples of every clip in a run from files on disk (`run_clip(client=None)`): picks up
    new review verdicts. Never calls the API."""
    from ..coc.pipeline import run_clip

    run_dir = cat.run_dir(run)
    clips = cat.run_clips(run)
    cfg = coc_config()
    out = []
    for i, cid in enumerate(clips):
        tags = cat.cfg.cut_in_dir / cid / "tags.jsonl"
        s = run_clip(cat.clip_dir(cid), run_dir, tags if tags.is_file() else None, None, cfg)
        out.append({"clip_id": cid, "reused": s.reused, "errors": s.errors})
        progress(i + 1, len(clips))
    return {"run": run, "clips": out}
