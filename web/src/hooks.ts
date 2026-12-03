import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { fileUrl, getCoc, getExports, getFileJson, getSample, getSamples, getTimeline, requestErrorCode, type CocItem, type ExportEntry, type SampleDetail, type SampleList, type Timeline } from "./api";

interface Loaded<T> { data: T | null; error: string | null; errorCode: string | null }
const emptyLoad = { data: null, error: null, errorCode: null };

function useLoad<T>(load: (() => Promise<T>) | null, deps: unknown[], keepPrevious = false) {
  const [state, setState] = useState<Loaded<T>>(emptyLoad);
  useEffect(() => {
    if (!keepPrevious) setState(emptyLoad);
    if (!load) return;
    let live = true;
    load().then((data) => live && setState({ ...emptyLoad, data }))
      .catch((e: Error & { status?: number }) => live && setState((previous) => ({
        data: keepPrevious ? previous.data : null,
        error: e.message,
        errorCode: requestErrorCode(e),
      })));
    return () => { live = false; };
  }, deps);
  const updateData = useCallback((update: (data: T) => T) => {
    setState((previous) => previous.data === null ? previous : { ...previous, data: update(previous.data) });
  }, []);
  return { ...state, updateData };
}

export const useTimeline = (runId: string, clip: string, revision = 0) =>
  useLoad<Timeline>(() => getTimeline(runId, clip), [runId, clip, revision]);

/** JSON file of the run; `path` null means "not available" (nothing is fetched). */
export const useRunJson = <T,>(runId: string, path: string | null, revision = 0) =>
  useLoad<T>(path ? () => getFileJson<T>(runId, path) : null, [runId, path, revision]);

function hashT(): number {
  const q = window.location.hash.split("?")[1] ?? "";
  const t = Number(new URLSearchParams(q).get("t"));
  return Number.isFinite(t) && t >= 0 ? t : 0;
}

/** Cursor time (s) of a step page, mirrored in the hash as `&t=` so a URL reproduces the view.
 *  The hash is written with replaceState (no history entry, no hashchange) a little after the last change. */
export function useCursor(): [number, (t: number) => void] {
  const [t, setT] = useState(hashT);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => {
    const onHash = () => {
      window.clearTimeout(timer.current);
      setT(hashT());
    };
    window.addEventListener("hashchange", onHash);
    return () => { window.removeEventListener("hashchange", onHash); window.clearTimeout(timer.current); };
  }, []);

  const set = useCallback((v: number) => {
    setT(v);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      const [path, q = ""] = window.location.hash.split("?");
      const params = new URLSearchParams(q);
      params.set("t", v.toFixed(2));
      history.replaceState(null, "", `${path}?${params.toString()}`);
    }, 250);
  }, []);
  return [t, set];
}

export function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const id = window.setTimeout(() => setV(value), ms);
    return () => window.clearTimeout(id);
  }, [value, ms]);
  return v;
}

/** Put the initial visible selection in the hash without adding a history entry. */
export function useInitialItemKey(key: string | null | undefined, selected: string | undefined,
                                  onSelectItem?: (key: string, replace?: boolean) => void) {
  useEffect(() => {
    if (key == null && selected) onSelectItem?.(selected, true);
  }, [key, selected, onSelectItem]);
}

export function useElementWidth(ref: RefObject<HTMLElement | null>): number {
  const [w, setW] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return w;
}

async function getJsonl<T>(url: string): Promise<T[]> {
  const r = await fetch(url);
  if (!r.ok) throw Object.assign(new Error(`${r.status} ${url}`), { status: r.status });
  return (await r.text()).split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l) as T);
}

/** JSON-lines file of the run (one object per line). */
export const useRunJsonl = <T,>(runId: string, path: string | null) =>
  useLoad<T[]>(path ? () => getJsonl<T>(fileUrl(runId, path)) : null, [runId, path]);

export const useExports = (runId: string | undefined, phase: 1 | 2 | undefined, revision: number) =>
  useLoad<ExportEntry[]>(runId && phase ? () => getExports(runId, phase) : null, [runId, phase, revision], true);

export const useSamples = (runId: string, phase: 1 | 2, revision = 0) =>
  useLoad<SampleList>(() => getSamples(runId, phase), [runId, phase, revision]);

export const useSample = (runId: string, phase: 1 | 2, id: string | null) =>
  useLoad<SampleDetail>(id ? () => getSample(runId, phase, id) : null, [runId, phase, id]);

/** Text file of the run. */
export const useRunText = (runId: string, path: string | null) =>
  useLoad<string>(path ? () => fetch(fileUrl(runId, path)).then((r) => (r.ok ? r.text() : Promise.reject(new Error(String(r.status))))) : null,
    [runId, path]);

export const useCoc = (runId: string, revision = 0) =>
  useLoad<CocItem[]>(() => getCoc(runId), [runId, revision], revision > 0);
