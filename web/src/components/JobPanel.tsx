import { useEffect, useRef, useState } from "react";
import { getCurrentJob, getJobLog, startJob, type Job, type Step } from "../api";
import ApiConfirm from "./ApiConfirm";

/** Steps the web runs by itself (the paid P2.2 / P2.3 have the cost gate, training has none). */
export const WEB_RUNNABLE = new Set(["T1", "T2", "T3", "T3e", "T4", "P1.1", "P1.2", "P2.1", "P2.4", "P2.5"]);

interface Props { runId: string; step: Step; hasKey: boolean; onFinished: () => void }

const STATUS_TEXT = { running: "đang chạy", done: "xong", failed: "lỗi" } as const;

/** The run / overwrite buttons of a step and the live log of the running job (kept on a page reload). */
export default function JobPanel({ runId, step, hasKey, onFinished }: Props) {
  const [job, setJob] = useState<Job | null>(null);
  const [lines, setLines] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<Job["status"] | null>(null);
  const next = useRef(0);
  const box = useRef<HTMLPreElement>(null);
  const finished = useRef(onFinished);
  finished.current = onFinished;

  // pick up a job that is already running (page reload, another tab)
  useEffect(() => { getCurrentJob().then((j) => j && j.run_id === runId && follow(j)).catch(() => undefined); }, [runId]);

  const follow = (j: Job) => { next.current = 0; setLines([]); setError(null); setStatus(j.status); setJob(j); };

  useEffect(() => {
    if (!job || status !== "running") return;
    let live = true;
    const tick = () => {
      getJobLog(job.job_id, next.current).then((l) => {
        if (!live) return;
        next.current = l.next;
        if (l.lines.length) setLines((old) => [...old, ...l.lines]);
        if (l.status !== "running") { setStatus(l.status); finished.current(); }
      }).catch(() => undefined);
    };
    tick();
    const id = window.setInterval(tick, 1200);
    return () => { live = false; window.clearInterval(id); };
  }, [job, status]);

  useEffect(() => { if (box.current) box.current.scrollTop = box.current.scrollHeight; }, [lines]);

  const busy = status === "running";
  const hasOutput = step.status.how === "run" || step.status.how === "reuse";
  const humanNote = step.human.length ? ` File người viết (${step.human.join(", ")}) không bị ghi đè.` : "";
  const run = (overwrite: boolean) => {
    if (overwrite && !window.confirm(`${step.id} đã có output, chạy lại sẽ ghi đè.${humanNote} Tiếp tục?`)) return;
    startJob(runId, [step.id.toLowerCase()], overwrite).then(follow).catch((e: Error) => setError(e.message));
  };

  const isApi = step.id === "P2.2" || step.id === "P2.3"; // one shared estimate, one call running both
  return (
    <section className="jobpanel">
      {WEB_RUNNABLE.has(step.id) && (
        <div className="actions">
          <button onClick={() => run(hasOutput)} disabled={busy}>{hasOutput ? "Ghi đè (chạy lại)" : "Chạy"}</button>
          <span className="muted">Chạy cho mọi clip của run.</span>
        </div>
      )}
      {isApi && <ApiConfirm runId={runId} hasKey={hasKey} busy={busy} hasOutput={hasOutput} onStarted={() => getCurrentJob().then((j) => j && follow(j))} />}
      {error && <p className="error">{error}</p>}
      {job && (
        <div className="joblog">
          <div>Việc <span className="mono">{job.steps.join(", ")}</span>: <span className={`badge badge-job-${status}`}>{status ? STATUS_TEXT[status] : ""}</span></div>
          <pre ref={box} className="mono">{lines.join("\n") || "(chưa có log)"}</pre>
        </div>
      )}
    </section>
  );
}
