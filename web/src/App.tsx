import { useCallback, useEffect, useState } from "react";
import { clipLabel, getRun, getRuns, type RunDetail, type RunSummary } from "./api";
import AddClipDialog from "./components/AddClipDialog";
import NewRunDialog from "./components/NewRunDialog";
import ExportView from "./views/ExportView";
import Sidebar, { EXPORT_ID } from "./components/Sidebar";
import StepPage from "./components/StepPage";
import { VIEWS } from "./views";

interface Loc { runId: string | null; stepId: string | null; clip: string | null; t: string | null }

function parseHash(): Loc {
  const [path, query = ""] = window.location.hash.replace(/^#/, "").split("?");
  const m = /^\/run\/([^/]+)(?:\/step\/([^/]+))?/.exec(path);
  const dec = (s: string | undefined) => (s ? decodeURIComponent(s) : null);
  const q = new URLSearchParams(query);
  return { runId: dec(m?.[1]), stepId: dec(m?.[2]), clip: q.get("clip"), t: q.get("t") };
}

function formatHash(l: Loc): string {
  if (!l.runId) return "#/";
  let h = `#/run/${encodeURIComponent(l.runId)}`;
  if (l.stepId) h += `/step/${encodeURIComponent(l.stepId)}`;
  const q = new URLSearchParams();
  if (l.clip) q.set("clip", l.clip);
  if (l.t) q.set("t", l.t); // cursor time of the step views (written by useCursor)
  const qs = q.toString();
  return qs ? `${h}?${qs}` : h;
}

export default function App() {
  const [loc, setLoc] = useState<Loc>(parseHash);
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [run, setRun] = useState<RunDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [rev, setRev] = useState(0); // bumped when a job ends: reloads the run status and the step's files
  const [dialog, setDialog] = useState<"run" | "clip" | null>(null);

  const go = useCallback((patch: Partial<Loc>) => {
    window.location.hash = formatHash({ ...parseHash(), ...patch });
  }, []);

  useEffect(() => {
    const onHash = () => setLoc(parseHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const loadRuns = useCallback(() => getRuns().then(setRuns).catch((e: Error) => setError(e.message)), []);
  useEffect(() => { loadRuns(); }, [loadRuns]);

  // Default to the newest run
  useEffect(() => {
    if (runs && runs.length && !loc.runId) {
      window.location.replace(formatHash({ runId: runs[0].run_id, stepId: null, clip: null, t: null }));
    }
  }, [runs, loc.runId]);

  useEffect(() => {
    if (!loc.runId) { setRun(null); return; }
    let live = true;
    getRun(loc.runId).then((r) => live && (setRun(r), setError(null))).catch((e: Error) => live && setError(e.message));
    return () => { live = false; };
  }, [loc.runId, rev]);
  useEffect(() => { setRun(null); setError(null); }, [loc.runId]);

  // Fill in the default step and clip
  useEffect(() => {
    if (!run || run.run_id !== loc.runId) return;
    const stepId = loc.stepId && (loc.stepId === EXPORT_ID || run.steps.some((s) => s.id === loc.stepId)) ? loc.stepId : run.steps[0]?.id ?? null;
    const clip = loc.clip && run.clips.includes(loc.clip) ? loc.clip : run.clips[0] ?? null;
    if (stepId !== loc.stepId || clip !== loc.clip) {
      window.location.replace(formatHash({ runId: run.run_id, stepId, clip, t: loc.t }));
    }
  }, [run, loc]);

  const step = run?.steps.find((s) => s.id === loc.stepId) ?? null;

  return (
    <div className="app">
      <header className="topbar">
        <strong>tagdrive</strong>
        <label>
          Run
          <select value={loc.runId ?? ""} onChange={(e) => go({ runId: e.target.value, stepId: null, clip: null, t: null })}>
            {(runs ?? []).map((r) => <option key={r.run_id} value={r.run_id}>{r.run_id} ({r.mode})</option>)}
          </select>
        </label>
        {run && (
          <label>
            Clip
            <select value={loc.clip ?? ""} onChange={(e) => go({ clip: e.target.value })}>
              {run.clips.map((c) => <option key={c} value={c} title={c}>{clipLabel(c)}</option>)}
            </select>
          </label>
        )}
        <span className="spacer" />
        <button className="plain" onClick={() => setDialog("run")}>Run mới</button>
        <button className="plain" onClick={() => setDialog("clip")}>Thêm clip</button>
      </header>
      <div className="body">
        {run && <Sidebar steps={run.steps} current={loc.stepId} onSelect={(id) => go({ stepId: id })} />}
        <main>
          {error && <p className="error">Lỗi: {error}</p>}
          {runs && runs.length === 0 && <p className="muted">Chưa có run nào trong thư mục data.</p>}
          {run && loc.stepId === EXPORT_ID && <ExportView runId={run.run_id} />}
          {run && step && <StepPage runId={run.run_id} step={step} clip={loc.clip ?? undefined} view={VIEWS[step.id]}
            rev={rev} hasKey={run.has_api_key} onFinished={() => setRev((r) => r + 1)} />}
        </main>
      </div>
      {dialog === "run" && (
        <NewRunDialog onClose={() => setDialog(null)}
          onCreated={(id) => { setDialog(null); loadRuns(); go({ runId: id, stepId: null, clip: null, t: null }); }} />
      )}
      {dialog === "clip" && <AddClipDialog onClose={() => setDialog(null)} onAdded={() => undefined} />}
    </div>
  );
}
