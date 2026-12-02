export interface Route {
  runId: string | null;
  node: string | null;
  tab: "overview" | "data" | "technical" | null;
  clip: string | null;
  t: string | null;
  key: string | null;
}

export function parseHash(hash: string): Route {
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
    key: query.get("key"),
  };
}

export function hashWith(hash: string, patch: Partial<Route>): string {
  const route = { ...parseHash(hash), ...patch };
  const path = route.runId ? `#/run/${encodeURIComponent(route.runId)}` : "#/";
  const query = new URLSearchParams();
  for (const key of ["node", "tab", "clip", "t", "key"] as const) {
    const value = route[key];
    if (value !== null) query.set(key, value);
  }
  const search = query.toString();
  return search ? `${path}?${search}` : path;
}
