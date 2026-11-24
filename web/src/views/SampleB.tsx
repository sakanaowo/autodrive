// A -> B on one clip: which t0 give a driving sample, the times a sample is built from, its trajectory in
// the vehicle frame at t0, its 8 x 4 images, and its keys.
import { useEffect, useRef, useState } from "react";
import { api, frameUrl, type SampleB, type SampleKey, type T0s, type Timeline as TL } from "../api";
import { SeriesPlot, type Band } from "./Plots";

type ValidB = Extract<SampleB, { valid: true }>;

const SAMPLE_GAP_MS = 200; // at most 5 sample fetches per second, also while the player moves the cursor

/**
 * Sample at t0. Throttled, not debounced: while the cursor keeps moving (player) a fetch still goes out every
 * SAMPLE_GAP_MS for the latest t0, and the last sample stays until the next one arrives. Late answers to
 * older requests are dropped.
 */
export function useSampleB(clip: string, t0_us: number | null): SampleB | null {
  const [data, setData] = useState<{ clip: string; s: SampleB } | null>(null);
  const want = useRef(t0_us);
  want.current = t0_us;
  const timer = useRef<number | null>(null);
  const last = useRef(0);
  const seq = useRef(0);
  useEffect(() => {
    if (t0_us === null || timer.current !== null) return; // a scheduled fetch will take the latest t0
    timer.current = window.setTimeout(() => {
      timer.current = null;
      last.current = performance.now();
      const t = want.current;
      if (t === null) return;
      const id = ++seq.current;
      api
        .sampleB(clip, t)
        .then((s) => id === seq.current && setData({ clip, s }))
        .catch(() => id === seq.current && setData(null));
    }, Math.max(0, SAMPLE_GAP_MS - (performance.now() - last.current)));
  }, [clip, t0_us]);
  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
      timer.current = null;
    },
    [clip],
  );
  return data && data.clip === clip ? data.s : null;
}

/** t0 = cursor on the 0.1 s grid. */
export const t0Of = (t: number) => Math.max(0, Math.round(t * 10)) * 100_000;

export function reasonName(kind: string | null, camera: string | null): string {
  const cam = camera ? ` ${camera}` : "";
  switch (kind) {
    case "ok":
      return "hợp lệ";
    case "image_window":
      return `thiếu ảnh${cam}`;
    case "trajectory_window":
      return "thiếu quỹ đạo";
    case "camera_gap":
      return `mất frame${cam}`;
    case "nav_poor":
      return "định vị kém";
    case "speed_mismatch":
      return "tốc độ lệch";
    default:
      return kind ?? "không rõ";
  }
}

const REASON_COLOR: Record<string, string> = {
  image_window: "#b0b6ba",
  trajectory_window: "#8a9196",
  camera_gap: "#c4433a",
  nav_poor: "#e39a92",
  speed_mismatch: "#d98c3a",
};

/** Runs of equal status -> bands (a t0 covers [t0, t0 + step)). */
function runs(r: T0s, keep: (s: string) => boolean): Band[] {
  const out: Band[] = [];
  const step = r.step_us / 1e6;
  r.t0_us.forEach((t, i) => {
    const s = r.status[i];
    if (!keep(s)) return;
    const label = reasonName(s, r.camera[i]);
    const last = out[out.length - 1];
    if (last && last.label === label && Math.abs(last.end_s - t / 1e6) < 1e-6) last.end_s = t / 1e6 + step;
    else out.push({ start_s: t / 1e6, end_s: t / 1e6 + step, label, color: s === "ok" ? "#7dbf95" : (REASON_COLOR[s] ?? "#8a9196") });
  });
  return out;
}

/** Rule a rejection breaks, numbered as in the sampling note: 1 trajectory window, 2 image window, 3 flagged interval. */
export function reasonRule(kind: string | null): number | null {
  if (kind === "trajectory_window") return 1;
  if (kind === "image_window") return 2;
  if (kind === "camera_gap" || kind === "nav_poor" || kind === "speed_mismatch") return 3;
  return null;
}

const FAIL = "#d0534a";

/** Window [a, b] as bands; with `inside`, the part outside it is red, otherwise all of it is red when `fail`. */
function windowBands(a: number, b: number, label: string, color: string, fail: boolean, inside?: [number, number]): Band[] {
  if (!fail) return [{ start_s: a, end_s: b, label, color }];
  if (!inside) return [{ start_s: a, end_s: b, label, color: FAIL }];
  const [lo, hi] = inside;
  const out: Band[] = [];
  if (a < lo) out.push({ start_s: a, end_s: Math.min(b, lo), label: "ngoài", color: FAIL });
  if (b > lo && a < hi) out.push({ start_s: Math.max(a, lo), end_s: Math.min(b, hi), label, color });
  if (b > hi) out.push({ start_s: Math.max(a, hi), end_s: b, label: "ngoài", color: FAIL });
  return out;
}

/**
 * Valid / rejected t0 over the clip, then the two windows of the t0 at the cursor and the flagged intervals
 * they must not touch. The window that rejects the t0 is red (only its outside part for rules 1 and 2).
 */
export function T0Strip({ r, tl, t, onSeek }: { r: T0s; tl: TL; t: number; onSeek: (t: number) => void }) {
  const t0 = t0Of(t) / 1e6;
  const step = r.step_us / 1e6;
  const end = r.t0_us[r.t0_us.length - 1] / 1e6 + step;
  const i = r.t0_us.indexOf(t0Of(t));
  const status = r.status[i] ?? null;
  const ok = i >= 0 && status === "ok";
  const rule = ok ? null : reasonRule(status);
  const quality: Band[] = tl.quality.map((q) => ({ start_s: q.start_s, end_s: q.end_s, label: reasonName(q.kind, q.camera), color: REASON_COLOR[q.kind] ?? "#c4433a" }));
  const imageFail = rule === 2 || status === "camera_gap";
  const trajFail = rule === 1 || (rule === 3 && !imageFail);
  // axis: from the earliest history any t0 can have (inside egomotion) to the last t0
  const from = Math.max(r.ego_span_s[0], r.t0_us[0] / 1e6 - 1.5 - 0.1);
  const why = ok ? "hợp lệ" : `bị loại (${rule ?? "?"}): ${reasonName(status, r.camera[i] ?? null)}`;
  return (
    <SeriesPlot
      ts={[from, end]}
      t={t}
      onSeek={onSeek}
      marks={[{ t: t0, ok, label: `t0 ${t0.toFixed(1)} s ${why}` }]}
      lanes={[
        { label: "t0 hợp lệ", bands: runs(r, (s) => s === "ok") },
        { label: "t0 bị loại", bands: runs(r, (s) => s !== "ok") },
        {
          label: "cửa sổ quỹ đạo",
          bands: [
            ...windowBands(t0 - 1.5, t0, "quá khứ 1.5 s", "#86a4e3", trajFail, rule === 1 ? r.ego_span_s : undefined),
            ...windowBands(t0, t0 + 6.4, "tương lai 6.4 s", "#7dbf95", trajFail, rule === 1 ? r.ego_span_s : undefined),
          ],
        },
        {
          label: "cửa sổ ảnh",
          bands: windowBands(t0 - 0.3, t0 + 0.02, "4 ảnh", "#e5b21a", imageFail, rule === 2 ? r.camera_span_s : undefined),
        },
        { label: "đoạn lỗi", bands: quality },
      ]}
    />
  );
}

type TickRow = { label: string; times_s: number[]; cls: string };

/** Times on one axis: raw egomotion rows against the sample's target times. */
export function TimeTicks({ from, to, rows, t0, note }: { from: number; to: number; rows: TickRow[]; t0: number; note?: string }) {
  const W = 1000, L = 150, RH = 22, top = 6;
  const H = top + rows.length * RH + 22;
  const x = (s: number) => L + ((s - from) / (to - from)) * (W - L - 10);
  const span = to - from;
  const tickStep = span > 4 ? 1 : span > 1 ? 0.2 : 0.1;
  const ticks: number[] = [];
  for (let s = Math.ceil((from - t0) / tickStep) * tickStep; s <= to - t0 + 1e-9; s += tickStep) ticks.push(s);
  return (
    <svg className="plot ticks" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={note ?? "Mốc thời gian"}>
      {ticks.map((s) => (
        <g key={s.toFixed(2)}>
          <line className="grid" x1={x(t0 + s)} x2={x(t0 + s)} y1={top} y2={H - 18} />
          <text className="tick" x={x(t0 + s)} y={H - 5}>
            {Math.abs(s) < 1e-9 ? "t0" : `${s > 0 ? "+" : "−"}${Math.abs(s).toFixed(tickStep < 1 ? 1 : 0)}`}
          </text>
        </g>
      ))}
      {rows.map((r, i) => {
        const y0 = top + i * RH;
        return (
          <g key={r.label} className={`trow ${r.cls}`}>
            <text className="lab" x={4} y={y0 + 15}>
              {r.label}
            </text>
            {r.times_s
              .filter((s) => s >= from - 1e-9 && s <= to + 1e-9)
              .map((s, k) => (
                <line key={k} x1={x(s)} x2={x(s)} y1={y0 + 3} y2={y0 + RH - 3} />
              ))}
          </g>
        );
      })}
      <line className="cursor" x1={x(t0)} x2={x(t0)} y1={top} y2={H - 18} />
    </svg>
  );
}

export function sampleRows(s: ValidB): TickRow[] {
  return [
    { label: "egomotion (~100 Hz)", times_s: s.ego_t_us.map((v) => v / 1e6), cls: "raw" },
    { label: "16 mốc quá khứ", times_s: s.times_us.history.map((v) => v / 1e6), cls: "hist" },
    { label: "64 mốc tương lai", times_s: s.times_us.future.map((v) => v / 1e6), cls: "fut" },
    { label: "4 mốc ảnh", times_s: s.times_us.images.map((v) => v / 1e6), cls: "img" },
  ];
}

/** 1, 2 or 5 times a power of ten, not above `max`. */
export function niceLength(max: number): number {
  const p = Math.pow(10, Math.floor(Math.log10(max)));
  return [5, 2, 1].map((k) => k * p).find((v) => v <= max) ?? p;
}

/** Trajectory of the sample seen from above in the vehicle frame at t0 (nose up, left to the left). */
export function TrajPlot({ s }: { s: Pick<ValidB, "history_xyz" | "future_xyz"> }) {
  const S = 300;
  const pts = [...s.history_xyz, ...s.future_xyz];
  const px = pts.map((p) => -p[1]);
  const py = pts.map((p) => p[0]);
  const minX = Math.min(...px, -2), maxX = Math.max(...px, 2), minY = Math.min(...py, -3), maxY = Math.max(...py, 3);
  const size = Math.max(maxX - minX, maxY - minY, 10) * 1.12;
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  const sx = (v: number) => S / 2 + ((v - cx) / size) * S;
  const sy = (v: number) => S / 2 - ((v - cy) / size) * S;
  const line = (arr: number[][]) => arr.map((p, k) => `${k ? "L" : "M"}${sx(-p[1]).toFixed(1)},${sy(p[0]).toFixed(1)}`).join("");
  const scale = niceLength(size / 4);
  const car = { w: 1.9, front: 3.6, rear: 1.0 }; // the vehicle origin is near the rear axle
  const label = (p: number[], text: string) => (
    <text className="tick" x={sx(-p[1]) + 6} y={sy(p[0]) + 4} style={{ textAnchor: "start" }}>
      {text}
    </text>
  );
  return (
    <svg className="plot square" viewBox={`0 0 ${S} ${S}`} role="img" aria-label="Quỹ đạo của mẫu trong hệ xe lúc t0">
      <rect className="carbox" x={sx(-car.w / 2)} y={sy(car.front)} width={(car.w / size) * S} height={((car.front + car.rear) / size) * S} />
      <path className="traj-hist" d={line(s.history_xyz)} />
      <path className="traj-fut" d={line(s.future_xyz)} />
      {s.history_xyz.map((p, k) => (
        <circle key={`h${k}`} className="traj-hist-pt" cx={sx(-p[1])} cy={sy(p[0])} r={1.8} />
      ))}
      {s.future_xyz.map((p, k) => (
        <circle key={`f${k}`} className="traj-fut-pt" cx={sx(-p[1])} cy={sy(p[0])} r={1.8} />
      ))}
      {label(s.history_xyz[0], "−1.5 s")}
      {[19, 39, 63].map((k) => s.future_xyz[k] && <g key={k}>{label(s.future_xyz[k], `+${((k + 1) / 10).toFixed(0)} s`)}</g>)}
      <line className="scalebar" x1={12} x2={12 + (scale / size) * S} y1={S - 12} y2={S - 12} />
      <text className="tick" x={12} y={S - 18} style={{ textAnchor: "start" }}>
        {scale} m
      </text>
      <text className="tick" x={S - 8} y={14} style={{ textAnchor: "end" }}>
        mũi xe lúc t0 ↑
      </text>
    </svg>
  );
}

/** 8 cameras x 4 times: the frames the sample takes, with how far each is from its target time. */
export function SampleImages({ clip, s, onSeek }: { clip: string; s: ValidB; onSeek: (t: number) => void }) {
  const n = s.times_us.images.length;
  return (
    <div className="simgs" style={{ gridTemplateColumns: `72px repeat(${s.camera_names.length}, minmax(0, 1fr))` }}>
      <span />
      {s.camera_names.map((c) => (
        <b key={c} className="simg-cam">
          {c.replace("CAM_P_", "")}
        </b>
      ))}
      {Array.from({ length: n }, (_, j) => {
        const target = s.times_us.images[j];
        const rel = (target - s.t0_us) / 1e6;
        return (
          <div key={j} className="simg-row">
            <span className="simg-t">{Math.abs(rel) < 1e-9 ? "t0" : `t0 − ${Math.abs(rel).toFixed(1)} s`}</span>
            {s.camera_names.map((c, i) => {
              const actual = s.absolute_timestamps[i][j];
              const lag = Math.round((actual - target) / 1000) || 0; // no "-0"
              return (
                <button key={c} className="simg" onClick={() => onSeek(actual / 1e6)} title={`${s.image_files[i][j]}\nthời điểm thật ${(actual / 1e6).toFixed(3)} s, mốc ${(target / 1e6).toFixed(3)} s`}>
                  <img src={frameUrl(clip, c, s.image_frame_idx[i][j], 240)} alt="" loading="lazy" />
                  <span>
                    #{s.image_frame_idx[i][j]} <i className={Math.abs(lag) > 34 ? "late" : undefined}>{lag} ms</i>
                  </span>
                </button>
              );
            })}
          </div>
        );
      })}
    </div>
  );
}

const shape = (k: SampleKey) => (k.shape.length ? `(${k.shape.join(", ")})` : "số");

export function KeysTable({ s }: { s: ValidB }) {
  return (
    <table className="kftable cars keys">
      <thead>
        <tr>
          <th>khoá</th>
          <th>kích thước</th>
          <th>giá trị</th>
          <th>nghĩa</th>
        </tr>
      </thead>
      <tbody>
        {s.keys.map((k) => (
          <tr key={k.name}>
            <td className="mono">{k.name}</td>
            <td className="mono">{shape(k)}</td>
            <td className="num">{k.value === null ? "" : String(k.value).slice(0, 24)}</td>
            <td>{k.desc}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
