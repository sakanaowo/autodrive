import { useCallback, useEffect, useState } from "react";
import { clipLabel, getRun, getRuns, type RunDetail, type RunSummary } from "./api";
import Sidebar from "./components/Sidebar";
import StepPage from "./components/StepPage";

interface Loc { runId: string | null; stepId: string | null; clip: string | null }

function parseHash(): Loc {
  const [path, query = ""] = window.location.hash.replace(/^#/, "").split("?");
  const m = /^\/run\/([^/]+)(?:\/step\/([^/]+))?/.exec(path);
  const dec = (s: string | undefined) => (s ? decodeURIComponent(s) : null);
  return { runId: dec(m?.[1]), stepId: dec(m?.[2]), clip: new URLSearchParams(query).get("clip") };
}

function formatHash(l: Loc): string {
  if (!l.runId) return "#/";
  let h = `#/run/${encodeURIComponent(l.runId)}`;
  if (l.stepId) h += `/step/${encodeURIComponent(l.stepId)}`;
  if (l.clip) h += `?clip=${encodeURIComponent(l.clip)}`;
  return h;
}

export default function App() {
  const [loc, setLoc] = useState<Loc>(parseHash);
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [run, setRun] = useState<RunDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  const go = useCallback((patch: Partial<Loc>) => {
    window.location.hash = formatHash({ ...parseHash(), ...patch });
  }, []);

  useEffect(() => {
    const onHash = () => setLoc(parseHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    getRuns().then(setRuns).catch((e: Error) => setError(e.message));
  }, []);

  // Default to the newest run
  useEffect(() => {
    if (runs && runs.length && !loc.runId) {
      window.location.replace(formatHash({ runId: runs[0].run_id, stepId: null, clip: null }));
    }
  }, [runs, loc.runId]);

  useEffect(() => {
    setRun(null);
    setError(null);
    if (!loc.runId) return;
    let live = true;
    getRun(loc.runId).then((r) => live && setRun(r)).catch((e: Error) => live && setError(e.message));
    return () => { live = false; };
  }, [loc.runId]);

  // Fill in the default step and clip
  useEffect(() => {
    if (!run || run.run_id !== loc.runId) return;
    const stepId = loc.stepId && run.steps.some((s) => s.id === loc.stepId) ? loc.stepId : run.steps[0]?.id ?? null;
    const clip = loc.clip && run.clips.includes(loc.clip) ? loc.clip : run.clips[0] ?? null;
    if (stepId !== loc.stepId || clip !== loc.clip) {
      window.location.replace(formatHash({ runId: run.run_id, stepId, clip }));
    }
  }, [run, loc]);

  const step = run?.steps.find((s) => s.id === loc.stepId) ?? null;

  return (
    <div className="app">
      <header className="topbar">
        <strong>tagdrive</strong>
        <label>
          Run
          <select value={loc.runId ?? ""} onChange={(e) => go({ runId: e.target.value, stepId: null, clip: null })}>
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
      </header>
      <div className="body">
        {run && <Sidebar steps={run.steps} current={loc.stepId} onSelect={(id) => go({ stepId: id })} />}
        <main>
          {error && <p className="error">Lỗi: {error}</p>}
          {runs && runs.length === 0 && <p className="muted">Chưa có run nào trong thư mục data.</p>}
          {run && step && <StepPage runId={run.run_id} step={step} clip={loc.clip ?? undefined} />}
        </main>
      </div>
    </div>
  );
}
