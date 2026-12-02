import { useEffect, useState } from "react";
import { getPipeline, getRuns, type PipelineGraph, type PipelineNode, type RunSummary } from "./api";
import Term, { TermContextProvider } from "./components/Term";
import TopBar from "./components/TopBar";
import { I18nProvider, useT } from "./i18n";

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

function NodeSummary({ node }: { node: PipelineNode }) {
  const t = useT();
  const goal = t(`node.${node.id}.goal`);
  const [before, after] = goal.split("t0", 2);

  return (
    <TermContextProvider lane={node.lane}>
      <section>
        <h2>{t(`node.${node.id}.name`)}</h2>
        <p>
          {after === undefined ? goal : <>{before}<Term id="t0" />{after}</>}
          {node.id === "P2.1" && <> (<Term id="t0" />)</>}
        </p>
      </section>
    </TermContextProvider>
  );
}

function AppContent() {
  const t = useT();
  const [route, setRoute] = useState(() => parseHash(window.location.hash));
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [graph, setGraph] = useState<PipelineGraph | null>(null);
  const [runsError, setRunsError] = useState<string | null>(null);
  const [graphError, setGraphError] = useState<string | null>(null);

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

  const node = graph?.nodes.find((entry) => entry.id === route.node);

  return (
    <div className="app">
      <TopBar
        runs={runs}
        runId={route.runId}
        onSelectRun={(runId) => navigate({ runId, node: null, tab: null, clip: null, t: null })}
      />
      <div className="body">
        <main>
          <h1>{route.runId ?? t("pipeline.definition")}</h1>
          {runsError && <p className="error" role="alert">{t("error.load_runs", { error: runsError })}</p>}
          {graphError && <p className="error" role="alert">{t("error.load_pipeline", { error: graphError })}</p>}
          {graph && (
            <select
              aria-label={t("pipeline.select_node")}
              value={node?.id ?? ""}
              onChange={(event) => navigate({ node: event.target.value || null, tab: null, t: null })}
            >
              <option value="">{t("pipeline.select_node")}</option>
              {graph.nodes.map((entry) => (
                <option key={entry.id} value={entry.id}>{entry.id} · {t(`node.${entry.id}.name`)}</option>
              ))}
            </select>
          )}
          {node && <NodeSummary node={node} />}
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return <I18nProvider><AppContent /></I18nProvider>;
}
