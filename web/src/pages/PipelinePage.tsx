// Main page: compact pipeline graph on top, the selected node / step with its data in the middle,
// the shared timeline (one time cursor, play / pause) at the bottom.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, frameUrl, type Graph, type ReviewEntry } from "../api";
import { RouteMap } from "../graph/RouteMap";
import { Detail } from "../pipeline/Detail";
import { LANES, type Ctx } from "../pipeline/Visuals";
import { useFields } from "../views/FieldsView";
import { t0Of, useSampleB } from "../views/SampleB";
import { Timeline, type Lane, type LaneSource } from "../views/Timeline";
import { indexAt, useFetch } from "../util";

type Props = {
  clip: string;
  run?: string;
  node: string;
  step?: string;
  t?: number;
  kf?: number;
  onSelect: (node: string, step?: string) => void;
  onSeek: (t: number) => void;
  onKf: (t_us: number) => void;
  onNote: (id: string, graph: Graph) => void;
};

// the step whose output each timeline lane draws
const LANE_STEP: Record<Lane, [string, string]> = {
  speed: ["prep", "3"],
  long: ["kf_select", "1"],
  lat: ["kf_select", "1"],
  cut: ["kf_select", "3"],
  gap: ["prep", "4"],
  kf: ["kf_select", "6"],
};

function laneSources(g: Graph, onSelect: Props["onSelect"]): Partial<Record<Lane, LaneSource>> {
  const out: Partial<Record<Lane, LaneSource>> = {};
  for (const [lane, [nid, sno]] of Object.entries(LANE_STEP) as [Lane, [string, string]][]) {
    const n = g.nodes.find((x) => x.id === nid);
    const s = n?.steps.find((x) => x.no === sno);
    if (n && s) out[lane] = { title: `${n.label}, bước ${s.no}: ${s.name}`, open: () => onSelect(nid, sno) };
  }
  return out;
}

type Play = { from: number; to: number; start: number };
const FRAME_MS = 33; // cursor updates while playing: ~30 per second, the camera rate
const PRELOAD_S = 2; // CAM_P_F frames fetched ahead while playing

export function PipelinePage({ clip, run, node, step, t, kf, onSelect, onSeek, onKf, onNote }: Props) {
  const graph = useFetch(() => api.graph(clip, run), [clip, run]);
  const tl = useFetch(() => api.timeline(clip, run), [clip, run]);
  const tracks = useFetch(() => api.tracks(clip), [clip]);
  const cameras = useFetch(() => api.cameras(clip), [clip]);
  const sensors = useFetch(() => api.sensors(clip), [clip]);
  const nav = useFetch(() => api.nav(clip), [clip]);
  const [tick, setTick] = useState(0); // bumped after a review is saved
  const kfs = useFetch(run ? () => api.keyframes(run, clip) : null, [run, clip, tick]);
  const items = run && kfs.data ? kfs.data.items : null;
  // selected keyframe: from the URL, else the first labeled one
  const kfSel = kf ?? items?.find((k) => k.has_label)?.t_us ?? null;
  const detail = useFetch(run && kfSel !== null ? () => api.keyframe(run, clip, kfSel) : null, [run, clip, kfSel, tick]);

  // no cursor yet: start at the selected keyframe
  const cur = t ?? (kfSel ?? tl.data?.keyframes.find((k) => k.status === "ok")?.t_us ?? 0) / 1e6;
  const fields = useFields(clip, cur);
  const t0s = useFetch(() => api.t0s(clip), [clip]);
  const sampleB = useSampleB(clip, t0Of(cur));
  // CoC trace / Lấy mẫu CoC / C: labels of the run, the B sample at the selected keyframe and its C sample
  const needC = Boolean(run) && (node === "coc_trace" || node === "coc_sample" || node === "sample_c");
  const labels = useFetch(needC && run ? () => api.labels(run, clip) : null, [needC, run, clip, tick]);
  const sampleKf = useSampleB(clip, needC ? kfSel : null);
  const sampleC = useFetch(needC && run && kfSel !== null ? () => api.sampleC(run, clip, kfSel) : null, [needC, run, clip, kfSel, tick]);
  const refresh = useCallback(() => setTick((x) => x + 1), []);
  const note = useCallback((id: string) => graph.data && onNote(id, graph.data), [graph.data, onNote]);

  // player: moves the cursor in real time; any seek by hand stops it
  const [play, setPlay] = useState<Play | null>(null);
  const t1 = tl.data ? Math.max(tl.data.duration_s, tl.data.frame_t[tl.data.frame_t.length - 1] ?? 0) : 0;
  const startPlay = useCallback((from: number, to: number) => setPlay({ from, to, start: performance.now() }), []);
  const seek = useCallback(
    (s: number) => {
      setPlay(null);
      onSeek(s);
    },
    [onSeek],
  );
  useEffect(() => {
    if (!play) return;
    let raf = 0;
    let last = 0;
    const step = (now: number) => {
      const s = play.from + (now - play.start) / 1000;
      if (s >= play.to) {
        onSeek(play.to);
        setPlay(null);
        return;
      }
      if (now - last >= FRAME_MS) {
        last = now;
        onSeek(s);
      }
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [play, onSeek]);

  // fetch the next frames of the front camera while playing, so the picture keeps up
  const fetched = useRef(new Set<number>());
  const frameT = tl.data?.frame_t;
  useEffect(() => {
    if (!play || !frameT) return;
    const i0 = indexAt(frameT, cur);
    for (let i = i0; i < frameT.length && frameT[i] <= cur + PRELOAD_S; i++) {
      if (fetched.current.has(i)) continue;
      fetched.current.add(i);
      new Image().src = frameUrl(clip, "CAM_P_F", i, 960);
    }
  }, [play, frameT, cur, clip]);
  useEffect(() => fetched.current.clear(), [clip]);

  // Space plays / pauses (not while typing)
  const playing = play !== null;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== " " || (e.target as Element).closest?.("textarea, input, select, button")) return;
      e.preventDefault();
      if (playing) setPlay(null);
      else startPlay(cur >= t1 - 0.05 ? 0 : cur, t1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [playing, cur, t1, startPlay]);

  const onSaved = useCallback(
    (_e: ReviewEntry, next: boolean) => {
      setTick((x) => x + 1);
      if (!next || !items) return;
      const labeled = items.filter((k) => k.has_label);
      const i = labeled.findIndex((k) => k.t_us === kfSel);
      if (i >= 0 && i + 1 < labeled.length) onKf(labeled[i + 1].t_us);
    },
    [items, kfSel, onKf],
  );

  if (graph.error) return <p className="err">Không tải được sơ đồ: {graph.error}</p>;
  if (!graph.data) return <p className="muted">Đang tải...</p>;
  const g = graph.data;
  const n = g.nodes.find((x) => x.id === node) ?? g.nodes[0];
  const s = n.steps.find((x) => x.no === step) ?? n.steps[0];
  const ctx: Ctx = {
    clip,
    t: cur,
    onSeek: seek,
    tl: tl.data,
    tracks: tracks.data,
    cameras: cameras.data,
    sensors: sensors.data,
    nav: nav.data,
    fields,
    run,
    kfs: items,
    kf: kfSel,
    onKf,
    // the previous keyframe stays on screen (dimmed) while the next one loads, so the page keeps its height
    detail: detail.data && detail.data.clip_id === clip ? detail.data : null,
    detailStale: !detail.data || detail.data.t_us !== kfSel,
    detailError: detail.error,
    onSaved,
    play: startPlay,
    t0s: t0s.data,
    // the last sample stays while the next one loads (player): it names its own t0
    sampleB,
    labels: labels.data,
    sampleKf: sampleKf && sampleKf.t0_us === kfSel ? sampleKf : null,
    sampleC: sampleC.data && sampleC.data.clip_id === clip ? sampleC.data : null,
    sampleCStale: !sampleC.data || sampleC.data.t_us !== kfSel,
    sampleCError: sampleC.error,
    refresh,
  };

  return (
    <div className="pipe">
      <aside className="route-col">
        <RouteMap graph={g} node={n.id} step={s?.no} onSelect={onSelect} onNote={note} />
      </aside>
      <Detail graph={g} node={n} stepNo={s?.no} ctx={ctx} run={run} onSelect={onSelect} onNote={note} />
      <div className="tlbar">
        <div className="tl-head">
          <button
            className="playbtn"
            aria-pressed={playing}
            disabled={!tl.data}
            onClick={() => (playing ? setPlay(null) : startPlay(cur >= t1 - 0.05 ? 0 : cur, t1))}
            title="Phím cách: phát / dừng"
          >
            {playing ? "Dừng" : "Phát"}
          </button>
          <p className="tl-cap">Dải thời gian chung: đầu ra của các bước xếp theo thời gian của clip. Bấm tên một dòng để mở bước tạo ra nó; bấm vào dải để dời con trỏ.</p>
        </div>
        {tl.error && <p className="err">Dải thời gian: {tl.error}</p>}
        {tl.data && <Timeline tl={tl.data} t={cur} onSeek={seek} focus={(s?.view && LANES[s.view]) || []} sources={laneSources(g, onSelect)} />}
      </div>
    </div>
  );
}
