// What is being viewed lives in the URL (shareable, Back works) and is mirrored to localStorage
// so the app can offer to reopen the last session on this machine. Never synced between machines.
import { useCallback, useEffect, useState } from "react";

export const TABS = {
  graph: "Pipeline",
  results: "Kết quả",
} as const;
export type Tab = keyof typeof TABS;

export type Session = { clip?: string; run?: string; tab: Tab; node?: string; step?: string; kf?: number; t?: number };

const KEY = "tagdrive.ui.last";
const FIELDS = ["clip", "run", "tab", "node", "step", "kf", "t"] as const;

export function parse(search: string): Session {
  const q = new URLSearchParams(search);
  const num = (k: string) => (q.has(k) && q.get(k) !== "" && !Number.isNaN(Number(q.get(k))) ? Number(q.get(k)) : undefined);
  const tab = q.get("tab");
  return {
    clip: q.get("clip") ?? undefined,
    run: q.get("run") ?? undefined,
    tab: tab && tab in TABS ? (tab as Tab) : "graph",
    node: q.get("node") ?? undefined,
    step: q.get("step") ?? undefined,
    kf: num("kf"),
    t: num("t"),
  };
}

export function toSearch(s: Session): string {
  const q = new URLSearchParams();
  for (const k of FIELDS) {
    const v = s[k];
    if (v !== undefined && v !== null && v !== "") q.set(k, String(v));
  }
  return `?${q.toString()}`;
}

export function loadLast(): { session: Session; at: number } | null {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const v = JSON.parse(raw);
    return v && v.session ? v : null;
  } catch {
    return null; // storage blocked or corrupt: start fresh
  }
}

function saveLast(session: Session) {
  try {
    localStorage.setItem(KEY, JSON.stringify({ session, at: Date.now() }));
  } catch {
    /* storage blocked: the URL still holds the state */
  }
}

/** Session from the URL; `update` writes it back (push = new history entry, for tab / node changes). */
export function useSession(): [Session, (patch: Partial<Session>, push?: boolean) => void, boolean] {
  const initial = window.location.search.length > 1;
  const [session, setSession] = useState<Session>(() => parse(window.location.search));

  useEffect(() => {
    const onPop = () => setSession(parse(window.location.search));
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // every state change counts, also one opened from a link; an empty start page is not a session
  useEffect(() => {
    if (session.clip) saveLast(session);
  }, [session]);

  const update = useCallback((patch: Partial<Session>, push = false) => {
    setSession((prev) => {
      const next = { ...prev, ...patch };
      const search = toSearch(next);
      if (search !== window.location.search) {
        if (push) window.history.pushState(null, "", search);
        else window.history.replaceState(null, "", search);
      }
      return next;
    });
  }, []);

  return [session, update, initial];
}

/** "28/02 12:51" from "20260228_1251_VF6_01_..." */
export function clipShort(id: string): string {
  const m = /^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})/.exec(id);
  return m ? `${m[3]}/${m[2]} ${m[4]}:${m[5]}` : id;
}
