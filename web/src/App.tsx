import { useCallback, useEffect, useMemo, useState } from "react";
import { api, type Clip, type Graph, type Run } from "./api";
import { NoteDrawer } from "./NoteDrawer";
import { PipelinePage } from "./pages/PipelinePage";
import { ResultsPage } from "./pages/ResultsPage";
import { TABS, clipShort, loadLast, toSearch, useSession, type Session, type Tab } from "./session";

const DEFAULT_NODE = "raw";

/** Newest run that labeled this clip (a run = one paid VLM labeling pass, data/coc/<run>). */
function runFor(runs: Run[], clip: string): string | undefined {
  return runs
    .filter((r) => r.clips.includes(clip))
    .sort((a, b) => (b.updated ?? "").localeCompare(a.updated ?? ""))[0]?.name;
}

function ResumeBar({ last, onOpen, onDismiss }: { last: Session; onOpen: () => void; onDismiss: () => void }) {
  const parts: string[] = [];
  if (last.clip) parts.push(`clip ${clipShort(last.clip)}`);
  if (last.node) parts.push(`node ${last.node}${last.step ? `, bước ${last.step}` : ""}`);
  if (last.t !== undefined) parts.push(`t = ${last.t.toFixed(2)} s`);
  return (
    <div className="resume">
      <span>
        Phiên trước dừng ở <b>{parts.join(", ") || TABS[last.tab]}</b>.
      </span>
      <button className="btn primary" onClick={onOpen}>
        Mở lại
      </button>
      <button className="btn quiet" onClick={onDismiss}>
        Bắt đầu lại
      </button>
    </div>
  );
}

export function App() {
  const [session, update, fromUrl] = useSession();
  const [clips, setClips] = useState<Clip[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [resume, setResume] = useState<Session | null>(() => (fromUrl ? null : (loadLast()?.session ?? null)));
  const [note, setNote] = useState<{ path: string; title: string } | null>(null);

  useEffect(() => {
    Promise.all([api.clips(), api.runs()])
      .then(([c, r]) => {
        setClips(c.items);
        setRuns(r.items);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  // default clip, and the run that goes with the clip
  useEffect(() => {
    if (!clips.length) return;
    const clip = session.clip ?? clips[0].id;
    const run = runFor(runs, clip);
    if (clip !== session.clip || run !== session.run) update({ clip, run });
  }, [clips, runs, session.clip, session.run, update]);

  const run = useMemo(() => runs.find((r) => r.name === session.run), [runs, session.run]);
  const go = useCallback((tab: Tab) => update({ tab }, true), [update]);
  const select = useCallback((node: string, step?: string) => update({ node, step, tab: "graph" }, true), [update]);
  const seek = useCallback((t: number) => update({ t: Math.round(t * 1000) / 1000 }), [update]);
  const pickKf = useCallback((t_us: number) => update({ kf: t_us, t: t_us / 1e6 }, true), [update]);
  // from the results page: the keyframe in the review step, or the tracker step for a tracker-only cut-in
  const openKf = useCallback(
    (clip: string, t_us: number, where: "review" | "tracker" = "review") =>
      update(
        where === "review"
          ? { tab: "graph", clip, run: runFor(runs, clip), node: "coc_label", step: "4", kf: t_us, t: t_us / 1e6 }
          : { tab: "graph", clip, run: runFor(runs, clip), node: "kf_select", step: "3", kf: undefined, t: t_us / 1e6 },
        true,
      ),
    [update, runs],
  );
  const openNote = useCallback((id: string, graph: Graph) => {
    const n = graph.nodes.find((x) => x.id === id);
    if (n?.note) setNote({ path: n.note, title: n.label });
  }, []);
  const closeNote = useCallback(() => setNote(null), []);

  return (
    <>
      <header className="top">
        <div className="brand">
          <i aria-hidden="true" />
          tagdrive
        </div>
        <label className="pick">
          Clip
          <select
            value={session.clip ?? ""}
            onChange={(e) => update({ clip: e.target.value, run: runFor(runs, e.target.value), t: undefined, kf: undefined }, true)}
          >
            {clips.map((c) => (
              <option key={c.id} value={c.id}>
                {clipShort(c.id)} {c.vehicle ?? ""} ({c.duration_s.toFixed(1)} s)
              </option>
            ))}
          </select>
        </label>
        {session.clip && (
          <span className="runinfo" title="Lần chạy bước VLM (tốn tiền) mới nhất có clip này">
            {run ? `nhãn VLM: ${run.name} (${run.model}, ${run.reasoning_effort})` : "clip chưa có nhãn VLM"}
          </span>
        )}
        <nav className="tabs" role="tablist">
          {(Object.keys(TABS) as Tab[]).map((t) => (
            <button key={t} role="tab" aria-selected={session.tab === t} onClick={() => go(t)}>
              {TABS[t]}
            </button>
          ))}
        </nav>
      </header>
      {resume && (
        <ResumeBar
          last={resume}
          onOpen={() => {
            window.history.replaceState(null, "", toSearch(resume));
            update(resume);
            setResume(null);
          }}
          onDismiss={() => setResume(null)}
        />
      )}
      <main>
        {error && <p className="err">Không kết nối được server: {error}</p>}
        {session.tab === "graph" && session.clip ? (
          <PipelinePage
            clip={session.clip}
            run={session.run}
            node={session.node ?? DEFAULT_NODE}
            step={session.step}
            t={session.t}
            kf={session.kf}
            onSelect={select}
            onSeek={seek}
            onKf={pickKf}
            onNote={openNote}
          />
        ) : session.tab === "results" ? (
          <ResultsPage run={session.run ?? runs[0]?.name} onOpen={openKf} />
        ) : null}
      </main>
      <NoteDrawer path={note?.path ?? null} title={note?.title ?? ""} onClose={closeNote} />
    </>
  );
}
