import { useEffect, useRef, useState } from "react";
import { getCurrentJob, getPipeline, getRunReport, getRuns, type CurrentJob, type PipelineGraph, type RunReport, type RunSummary } from "./api";
import PipelineCanvas from "./canvas/PipelineCanvas";
import { POSITIONS } from "./canvas/layout";
import TopBar from "./components/TopBar";
import RunDialog from "./components/RunDialog";
import { I18nProvider, useT } from "./i18n";
import NodePanel from "./panel/NodePanel";

type Tab = "overview" | "data" | "technical";

interface Route {
  runId: string | null;
  node: string | null;
  tab: Tab | null;
  clip: string | null;
  t: string | null;
}

function parseHash(hash: string): Route {
  const queryStart = hash.indexOf("?");
  const path = queryStart < 0 ? hash.slice(1) : hash.slice(1, queryStart);
  const query = new URLSearchParams(queryStart < 0 ? "" : hash.slice(queryStart + 1));
  const run = /^\/run\/([^/]+)$/.exec(path);
  let runId: string | null = null;
  if (run) {
    try {
      runId = decodeURIComponent(run[1]);
    } catch {
      // A malformed run ID leaves the app in definition mode.
    }
  }

  const tab = query.get("tab");
  return {
    runId,
    node: query.get("node"),
    tab: tab === "overview" || tab === "data" || tab === "technical" ? tab : null,
    clip: query.get("clip"),
    t: query.get("t"),
  };
}

function formatHash(route: Route): string {
  const path = route.runId ? `#/run/${encodeURIComponent(route.runId)}` : "#/";
  const query = new URLSearchParams();
  for (const key of ["node", "tab", "clip", "t"] as const) {
    const value = route[key];
    if (value !== null) query.set(key, value);
  }
  const search = query.toString();
  return search ? `${path}?${search}` : path;
}

function navigate(patch: Partial<Route>) {
  window.location.hash = formatHash({ ...parseHash(window.location.hash), ...patch });
}

function AppContent() {
  const t = useT();
  const [route, setRoute] = useState(() => parseHash(window.location.hash));
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [graph, setGraph] = useState<PipelineGraph | null>(null);
  const [runsError, setRunsError] = useState<string | null>(null);
  const [graphError, setGraphError] = useState<string | null>(null);
  const [reportResult, setReportResult] = useState<{ runId: string; report?: RunReport; failed?: true } | null>(null);
  const [reportRevision, setReportRevision] = useState(0);
  const [runDialogOpen, setRunDialogOpen] = useState(false);
  const [runsRevision, setRunsRevision] = useState(0);
  const [currentJob, setCurrentJob] = useState<CurrentJob | null>(null);
  const [dataRevisions, setDataRevisions] = useState<Record<string, number>>({});
  const jobRef = useRef<CurrentJob | null>(null);
  const { runId } = route;

  const refreshReport = () => setReportRevision((revision) => revision + 1);
  const selectRun = (runId: string | null) => navigate({ runId, node: null, tab: null, clip: null, t: null });

  useEffect(() => {
    const onHash = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    let live = true;
    getRuns()
      .then((data) => {
        if (!live) return;
        setRuns(data);
        setRunsError(null);
      })
      .catch((error: Error) => { if (live) setRunsError(error.message); });
    return () => { live = false; };
  }, [runsRevision]);

  useEffect(() => {
    let live = true;
    getPipeline()
      .then((data) => { if (live) setGraph(data); })
      .catch((error: Error) => { if (live) setGraphError(error.message); });
    return () => { live = false; };
  }, []);

  useEffect(() => {
    let live = true;
    let timer: number | undefined;

    async function poll() {
      const previous = jobRef.current;
      try {
        const next = await getCurrentJob();
        // A start response received after the poll began is newer than its snapshot.
        if (!live || jobRef.current !== previous) return;
        jobRef.current = next;
        setCurrentJob(next);
        const finishedRunId = previous?.job_id !== next?.job_id ? previous?.run_id : undefined;
        if (finishedRunId) {
          setDataRevisions((revisions) => ({ ...revisions, [finishedRunId]: (revisions[finishedRunId] ?? 0) + 1 }));
        }
        if (runId && (next?.run_id === runId || finishedRunId === runId)) refreshReport();
      } catch {
        if (live && runId && jobRef.current?.run_id === runId) refreshReport();
      } finally {
        if (live) timer = window.setTimeout(poll, 2000);
      }
    }

    void poll();
    return () => { live = false; window.clearTimeout(timer); };
  }, [runId]);

  useEffect(() => {
    if (!runId) return;

    let live = true;
    getRunReport(runId)
      .then((report) => { if (live) setReportResult({ runId, report }); })
      .catch(() => {
        if (live) setReportResult((previous) => ({
          runId, report: previous?.runId === runId ? previous.report : undefined, failed: true,
        }));
      });
    return () => { live = false; };
  }, [runId, reportRevision]);

  const currentReport = reportResult?.runId === runId ? reportResult : undefined;
  const runningSteps = currentJob?.run_id === runId ? currentJob?.steps : undefined;
  const runReport = currentReport?.report;
  // The accepted job can be shown immediately while the report request is in flight.
  const nodes = runReport && runningSteps?.length
    ? Object.fromEntries(Object.entries(runReport.nodes).map(([id, report]) => [
        id, runningSteps.includes(id.toLowerCase()) ? { ...report, status: "running" as const } : report,
      ]))
    : runReport?.nodes;
  const displayedReport = runReport && nodes ? { ...runReport, nodes } : undefined;
  const selectedNode = route.node && Object.hasOwn(POSITIONS, route.node)
    ? graph?.nodes.find(({ id }) => id === route.node)
    : undefined;
  const clips = runReport?.clips ?? runs.find((run) => run.run_id === runId)?.clips;

  const selectNode = (node: string | null) => navigate({ node, tab: null, t: null });

  return (
    <div className="app">
      <TopBar
        runs={runs}
        runId={runId}
        onSelectRun={selectRun}
        onNewRun={() => setRunDialogOpen(true)}
      />
      <div className={selectedNode ? "body body-with-panel" : "body"}>
        <main className="pipeline-main">
          <h1>{runId ?? t("pipeline.definition")}</h1>
          {runsError && <p className="error" role="alert">{t("error.load_runs", { error: runsError })}</p>}
          {graphError && <p className="error" role="alert">{t("error.load_pipeline", { error: graphError })}</p>}
          {currentReport?.failed && <p className="run-report-notice" role="status">{t("run.report_unavailable")}</p>}
          {graph && (
            <PipelineCanvas
              graph={graph}
              report={displayedReport}
              selected={selectedNode?.id ?? null}
              onSelect={selectNode}
            />
          )}
        </main>
        {selectedNode && (
          <NodePanel
            key={JSON.stringify([runId, selectedNode.id])}
            nodeId={selectedNode.id}
            node={selectedNode}
            runId={runId ?? undefined}
            report={nodes?.[selectedNode.id]}
            apiHasOutput={!!(nodes?.["P2.2"]?.has_output || nodes?.["P2.3"]?.has_output)}
            reportLoading={!!runId && !currentReport}
            busy={!!currentJob}
            activeJobId={runningSteps?.includes(selectedNode.id.toLowerCase()) ? currentJob?.job_id : undefined}
            dataRevision={runId ? dataRevisions[runId] : undefined}
            clips={clips}
            clip={route.clip}
            tab={route.tab ?? "overview"}
            onSelectClip={(clip) => navigate({ clip, t: null })}
            onSelectTab={(tab) => navigate({ tab })}
            onDataSaved={refreshReport}
            onNewRun={() => setRunDialogOpen(true)}
            onJobStarted={(job) => {
              jobRef.current = job;
              setCurrentJob(job);
              refreshReport();
            }}
            onClose={() => selectNode(null)}
          />
        )}
      </div>
      {runDialogOpen && (
        <RunDialog onClose={() => setRunDialogOpen(false)} onCreated={(id) => {
          setRunDialogOpen(false);
          setRunsRevision((revision) => revision + 1);
          selectRun(id);
        }} />
      )}
    </div>
  );
}

export default function App() {
  return <I18nProvider><AppContent /></I18nProvider>;
}
