import { useEffect, useState } from "react";
import { getPipeline, getRunReport, getRuns, type PipelineGraph, type RunReport, type RunSummary } from "./api";
import PipelineCanvas from "./canvas/PipelineCanvas";
import { POSITIONS } from "./canvas/layout";
import TopBar from "./components/TopBar";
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
  const { runId } = route;

  useEffect(() => {
    const onHash = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    let live = true;
    getRuns()
      .then((data) => { if (live) setRuns(data); })
      .catch((error: Error) => { if (live) setRunsError(error.message); });
    getPipeline()
      .then((data) => { if (live) setGraph(data); })
      .catch((error: Error) => { if (live) setGraphError(error.message); });
    return () => { live = false; };
  }, []);

  useEffect(() => {
    if (!runId) return;

    let live = true;
    getRunReport(runId)
      .then((report) => { if (live) setReportResult({ runId, report }); })
      .catch(() => { if (live) setReportResult({ runId, failed: true }); });
    return () => { live = false; };
  }, [runId, reportRevision]);

  const currentReport = reportResult?.runId === runId ? reportResult : undefined;
  const selectedNode = route.node && Object.hasOwn(POSITIONS, route.node)
    ? graph?.nodes.find(({ id }) => id === route.node)
    : undefined;
  const clips = currentReport?.report?.clips ?? runs.find((run) => run.run_id === runId)?.clips;

  const selectNode = (node: string | null) => navigate({ node, tab: null, t: null });

  return (
    <div className="app">
      <TopBar
        runs={runs}
        runId={runId}
        onSelectRun={(runId) => navigate({ runId, node: null, tab: null, clip: null, t: null })}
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
              report={currentReport?.report}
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
            report={currentReport?.report?.nodes[selectedNode.id]}
            reportLoading={!!runId && !currentReport}
            clips={clips}
            clip={route.clip}
            tab={route.tab ?? "overview"}
            onSelectClip={(clip) => navigate({ clip, t: null })}
            onSelectTab={(tab) => navigate({ tab })}
            onDataSaved={() => setReportRevision((revision) => revision + 1)}
            onClose={() => selectNode(null)}
          />
        )}
      </div>
    </div>
  );
}

export default function App() {
  return <I18nProvider><AppContent /></I18nProvider>;
}
