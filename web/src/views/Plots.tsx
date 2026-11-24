// Small SVG plots used by the data / step views. Every plot that has a time axis takes the shared
// cursor t and can move it (onSeek).
import { useRef } from "react";
import type { Sensors, Timeline, Tracks } from "../api";
import { indexAt, metaColor, metaName } from "../util";

type Seek = (t: number) => void;

function useTimeAxis(t0: number, t1: number, x0: number, x1: number) {
  const x = (s: number) => x0 + ((s - t0) / (t1 - t0 || 1)) * (x1 - x0);
  const toT = (sx: number) => t0 + ((sx - x0) / (x1 - x0)) * (t1 - t0);
  return { x, toT };
}

function seekHandlers(ref: React.RefObject<SVGSVGElement | null>, W: number, toT: (sx: number) => number, onSeek?: Seek) {
  if (!onSeek) return {};
  const seek = (cx: number) => {
    const r = ref.current!.getBoundingClientRect();
    onSeek(toT(((cx - r.left) / r.width) * W));
  };
  return {
    onPointerDown: (e: React.PointerEvent) => seek(e.clientX),
    onPointerMove: (e: React.PointerEvent) => e.buttons === 1 && seek(e.clientX),
  };
}

/** One bar per sensor over its recorded span; the camera span is shaded. */
export function SensorChart({ sensors, t }: { sensors: Sensors; t: number }) {
  const W = 1000;
  const rows = sensors.sensors;
  const t0 = Math.min(...rows.map((r) => r.start_s));
  const t1 = Math.max(...rows.map((r) => r.end_s));
  const { x } = useTimeAxis(t0, t1, 120, 790);
  const top = 18;
  const H = top + rows.length * 19 + 20;
  const bot = H - 18;
  const ticks = [];
  for (let s = Math.ceil(t0 / 10) * 10; s <= t1; s += 10) ticks.push(s);
  const [c0, c1] = sensors.camera_span;
  return (
    <svg className="plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Thời gian ghi của từng cảm biến">
      <rect className="span" x={x(c0)} y={0} width={x(c1) - x(c0)} height={bot} />
      <text className="lab sub" x={(x(c0) + x(c1)) / 2} y={12} style={{ textAnchor: "middle" }}>
        camera ghi {c0.toFixed(0)}–{c1.toFixed(1)} s
      </text>
      {ticks.map((s) => (
        <g key={s}>
          <line className="grid" x1={x(s)} x2={x(s)} y1={top} y2={bot} />
          <text className="tick" x={x(s)} y={H - 4}>
            {s} s
          </text>
        </g>
      ))}
      {rows.map((r, i) => {
        const y = top + i * 19;
        return (
          <g key={r.name}>
            <text className="lab" x={4} y={y + 12}>
              {r.name}
            </text>
            <rect className={`sbar ${r.kind}`} x={x(r.start_s)} y={y + 2} width={Math.max(2, x(r.end_s) - x(r.start_s))} height={12} rx={2}>
              <title>
                {r.name}: {r.n} mẫu, {r.start_s.toFixed(2)} → {r.end_s.toFixed(2)} s
              </title>
            </rect>
            <text className="lab sub" x={806} y={y + 12}>
              {r.rate_hz?.toFixed(0)} Hz
              {r.kind === "csv" && (r.jitter_ms ?? 0) >= 1 ? `, rung ±${Math.round(r.jitter_ms!)} ms` : ""}
              {r.gaps ? `, mất ${r.gaps} frame` : ""}
            </text>
          </g>
        );
      })}
      <line className="cursor" x1={x(t)} x2={x(t)} y1={top} y2={bot} />
    </svg>
  );
}

export const SENSOR_LEGEND = "xanh lá: camera, xanh dương: LiDAR, xám: file CSV (NAV, IMU, tín hiệu xe); nền vàng: lúc camera ghi";

type PathProps = {
  xs: number[];
  ys: number[];
  ts: number[];
  t: number;
  span?: [number, number]; // highlighted time span (e.g. where the cameras recorded)
  frame?: "enu" | "vehicle"; // enu: x east, y north (north up); vehicle: x forward (up), y left
  label?: string;
};

/** Path seen from above, with the position at t. */
export function PathPlot({ xs, ys, ts, t, span, frame = "enu", label }: PathProps) {
  const S = 300;
  // screen coords: enu -> (east, north); vehicle -> (-left, forward)
  const px = frame === "enu" ? xs : ys.map((v) => -v);
  const py = frame === "enu" ? ys : xs;
  const minX = Math.min(...px), maxX = Math.max(...px), minY = Math.min(...py), maxY = Math.max(...py);
  const size = Math.max(maxX - minX, maxY - minY, 10) * 1.1;
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  const sx = (v: number) => S / 2 + ((v - cx) / size) * S;
  const sy = (v: number) => S / 2 - ((v - cy) / size) * S;
  const d = (ids: number[]) => ids.map((i, k) => `${k ? "L" : "M"}${sx(px[i]).toFixed(1)},${sy(py[i]).toFixed(1)}`).join("");
  const all = ts.map((_, i) => i);
  const inSpan = span ? all.filter((i) => ts[i] >= span[0] && ts[i] <= span[1]) : [];
  const i = indexAt(ts, t);
  const scale = Math.pow(10, Math.floor(Math.log10(size / 3)));
  return (
    <svg className="plot square" viewBox={`0 0 ${S} ${S}`} role="img" aria-label={label ?? "Đường đi nhìn từ trên"}>
      <path className="path-all" d={d(all)} />
      {inSpan.length > 1 && <path className="path-span" d={d(inSpan)} />}
      <circle className="path-start" cx={sx(px[0])} cy={sy(py[0])} r={3.5} />
      <circle className="path-now" cx={sx(px[i])} cy={sy(py[i])} r={5.5} />
      <line className="scalebar" x1={12} x2={12 + (scale / size) * S} y1={S - 12} y2={S - 12} />
      <text className="tick" x={12} y={S - 18} style={{ textAnchor: "start" }}>
        {scale} m
      </text>
      <text className="tick" x={S - 8} y={14} style={{ textAnchor: "end" }}>
        {frame === "enu" ? "bắc ↑" : "mũi xe ↑"}
      </text>
    </svg>
  );
}

/** A coloured segment on a lane row. */
export type Band = { start_s: number; end_s: number; label: string; color: string };
/** Segments of one kind (behaviour along / across, cut-in) on their own row under the curve. */
export type PlotLane = { label: string; bands: Band[] };
/** A vertical mark across curve and lanes: used (solid, labelled) or skipped (dashed). */
export type Mark = { t: number; ok: boolean; label?: string; title?: string };

/** Meta-action tags -> bands. */
export const metaBands = (tags: { tag: string; start_s: number; end_s: number }[]): Band[] =>
  tags.map((m) => ({ start_s: m.start_s, end_s: m.end_s, label: metaName(m.tag), color: metaColor(m.tag) }));

type SeriesProps = {
  ts: number[];
  vs?: number[]; // no curve: lanes and marks only
  t: number;
  onSeek?: Seek;
  unit?: string;
  lanes?: PlotLane[];
  marks?: Mark[];
  window?: [number, number];
};

const LANE_H = 18;
/** Dark or light label on a segment colour. */
const inkOn = (hex: string) => {
  const n = parseInt(hex.slice(1), 16);
  const lum = 0.299 * (n >> 16) + 0.587 * ((n >> 8) & 255) + 0.114 * (n & 255);
  return lum < 140 ? "#fcfcfa" : "#24282b";
};
const CHAR_W = 6.4; // width of one 11-unit character, to decide whether a label fits its segment

/**
 * Curve on top, segments as separate rows below (never painted over the curve), marks as vertical lines
 * through everything. A segment label is drawn only when it fits; the full text is the tooltip.
 */
export function SeriesPlot({ ts, vs, t, onSeek, unit, lanes = [], marks = [], window }: SeriesProps) {
  const ref = useRef<SVGSVGElement>(null);
  const W = 1000;
  const L = lanes.length ? 92 : 48;
  const top = marks.some((m) => m.label) ? 20 : 8;
  const curveH = vs ? 100 : 0;
  const laneTop = top + curveH + (vs && lanes.length ? 8 : 0);
  const bot = laneTop + lanes.length * (LANE_H + 3) - (lanes.length ? 3 : 0);
  const H = bot + 22;
  const { x, toT } = useTimeAxis(ts[0], ts[ts.length - 1], L, W - 8);
  const lo = vs ? Math.min(...vs) : 0;
  const hi = vs ? Math.max(...vs) : 1;
  const pad = (hi - lo) * 0.1 || 1;
  const digits = hi - lo >= 1 ? 1 : hi - lo >= 0.1 ? 2 : 3; // small ranges (curvature 1/m) need more decimals
  const y = (v: number) => top + curveH - ((v - (lo - pad)) / (hi - lo + 2 * pad)) * curveH;
  const d = vs ? ts.map((s, i) => `${i ? "L" : "M"}${x(s).toFixed(1)},${y(vs[i]).toFixed(1)}`).join("") : "";
  return (
    <svg ref={ref} className="plot" viewBox={`0 0 ${W} ${H}`} {...seekHandlers(ref, W, toT, onSeek)}>
      {window && !lanes.length && <rect className="span" x={x(window[0])} y={top} width={x(window[1]) - x(window[0])} height={bot - top} />}
      {vs && (
        <>
          {lo < 0 && hi > 0 && <line className="zero" x1={L} x2={W - 8} y1={y(0)} y2={y(0)} />}
          <path className="series" d={d} />
          {[lo, hi].map((v) => (
            <text key={v} className="tick" x={L - 4} y={y(v) + 4} style={{ textAnchor: "end" }}>
              {v.toFixed(digits)}
            </text>
          ))}
          {unit && (
            <text className="tick" x={4} y={top + curveH / 2 + 4} style={{ textAnchor: "start" }}>
              {unit}
            </text>
          )}
        </>
      )}
      {lanes.map((lane, i) => {
        const y0 = laneTop + i * (LANE_H + 3);
        return (
          <g key={lane.label}>
            <text className="lab" x={4} y={y0 + 13}>
              {lane.label}
            </text>
            <rect className="lane-bg" x={L} y={y0} width={W - 8 - L} height={LANE_H} />
            {lane.bands.length === 0 && (
              <text className="lab sub" x={L + 6} y={y0 + 13}>
                không có
              </text>
            )}
            {lane.bands.map((b) => {
              // drawn only inside the axis; the tooltip keeps the true range
              const a = Math.max(b.start_s, ts[0]);
              const e = Math.min(b.end_s, ts[ts.length - 1]);
              if (e < a) return null;
              const w = Math.max(1.5, x(e) - x(a));
              return (
                <g key={`${b.label}${b.start_s}`}>
                  <rect className="seg" x={x(a)} y={y0} width={w} height={LANE_H} fill={b.color}>
                    <title>
                      {b.label} {b.start_s.toFixed(2)}–{b.end_s.toFixed(2)} s
                    </title>
                  </rect>
                  {w > b.label.length * CHAR_W + 8 && (
                    <text className="seglab" x={x(a) + 4} y={y0 + 13} fill={inkOn(b.color)}>
                      {b.label}
                    </text>
                  )}
                </g>
              );
            })}
          </g>
        );
      })}
      {window && lanes.length > 0 &&
        [
          [ts[0], window[0]],
          [window[1], ts[ts.length - 1]],
        ]
          .filter(([a, b]) => b > a)
          .map(([a, b]) => <rect key={a} className="outside" x={x(a)} y={top} width={x(b) - x(a)} height={bot - top} />)}
      {marks.map((m, i) => (
        <g key={i} className={`mk${m.ok ? " ok" : ""}`}>
          <line x1={x(m.t)} x2={x(m.t)} y1={top - 2} y2={bot} />
          {m.label && (
            <text x={x(m.t) + 3} y={top - 6}>
              {m.label}
            </text>
          )}
          <title>{m.title ?? m.label ?? m.t.toFixed(2)}</title>
        </g>
      ))}
      {Array.from({ length: Math.max(0, Math.floor(ts[ts.length - 1]) - Math.ceil(ts[0]) + 1) }, (_, k) => Math.ceil(ts[0]) + k)
        .map((s) => (
          <text key={s} className="tick" x={x(s)} y={H - 6}>
            {s < 0 ? `−${-s}` : s}
          </text>
        ))}
      <line className="cursor" x1={x(t)} x2={x(t)} y1={top} y2={bot} />
    </svg>
  );
}

type LateralProps = { tracks: Tracks; t: number; onSeek?: Seek; hot: Set<number>; t1: number; maxFwd?: number };

/** Lateral offset of every tracked car over time (+ left, − right); the ego lane is the yellow band. */
export function LateralPlot({ tracks, t, onSeek, hot, t1, maxFwd = 30 }: LateralProps) {
  const ref = useRef<SVGSVGElement>(null);
  const W = 1000, H = 230, top = 8, bot = 206, YM = 8;
  const { x, toT } = useTimeAxis(0, t1, 48, W - 8);
  const y = (v: number) => top + ((YM - v) / (2 * YM)) * (bot - top);
  const lane = tracks.lane;
  const lanePath =
    lane &&
    lane.t.map((s, i) => `${i ? "L" : "M"}${x(s).toFixed(1)},${y(lane.left_m[i] ?? 0).toFixed(1)}`).join("") +
      [...lane.t]
        .reverse()
        .map((s, k) => `L${x(s).toFixed(1)},${y(lane.right_m[lane.t.length - 1 - k] ?? 0).toFixed(1)}`)
        .join("") +
      "Z";
  const line = (tr: Tracks["tracks"][number]) => {
    let out = "";
    let pen = false;
    tr.t.forEach((s, i) => {
      const v = tr.y_lat[i];
      const f = tr.x_fwd[i];
      if (v === null || f === null || f > maxFwd || Math.abs(v) > YM) {
        pen = false;
        return;
      }
      out += `${pen ? "L" : "M"}${x(s).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    return out;
  };
  return (
    <svg ref={ref} className="plot" viewBox={`0 0 ${W} ${H}`} {...seekHandlers(ref, W, toT, onSeek)}>
      {lanePath && <path className="laneband" d={lanePath} />}
      <line className="egoline" x1={48} x2={W - 8} y1={y(0)} y2={y(0)} />
      {[-6, -3, 0, 3, 6].map((v) => (
        <text key={v} className="tick" x={44} y={y(v) + 4} style={{ textAnchor: "end" }}>
          {v > 0 ? `+${v}` : v}
        </text>
      ))}
      {tracks.tracks
        .filter((tr) => !hot.has(tr.id))
        .map((tr) => (
          <path key={tr.id} className="trk" d={line(tr)}>
            <title>
              {tr.cls} {tr.id}
            </title>
          </path>
        ))}
      {tracks.tracks
        .filter((tr) => hot.has(tr.id))
        .map((tr) => (
          <path key={tr.id} className="trk hot" d={line(tr)}>
            <title>
              {tr.cls} {tr.id} (cut-in)
            </title>
          </path>
        ))}
      {Array.from({ length: Math.floor(t1) + 1 }, (_, s) => (
        <text key={s} className="tick" x={x(s)} y={H - 6}>
          {s}
        </text>
      ))}
      <text className="tick" x={4} y={top + 10} style={{ textAnchor: "start" }}>
        m
      </text>
      <line className="cursor" x1={x(t)} x2={x(t)} y1={top} y2={bot} />
    </svg>
  );
}

/** Where each camera lost frames, and the NAV / speed problems, over the camera span. */
export function QualityChart({ tl, cameras, t, onSeek }: { tl: Timeline; cameras: string[]; t: number; onSeek?: Seek }) {
  const ref = useRef<SVGSVGElement>(null);
  const kinds = [...cameras, "nav_poor", "speed_mismatch"];
  const W = 1000, H = 24 + kinds.length * 18;
  const t1 = tl.frame_t[tl.frame_t.length - 1];
  const { x, toT } = useTimeAxis(0, t1, 130, W - 8);
  return (
    <svg ref={ref} className="plot" viewBox={`0 0 ${W} ${H}`} {...seekHandlers(ref, W, toT, onSeek)}>
      {kinds.map((k, i) => {
        const yy = 4 + i * 18;
        const ivs = tl.quality.filter((q) => (q.camera ? q.camera === k : q.kind === k));
        return (
          <g key={k}>
            <text className="lab" x={4} y={yy + 11}>
              {k === "nav_poor" ? "định vị kém" : k === "speed_mismatch" ? "tốc độ lệch" : k}
            </text>
            <rect className="qbase" x={x(0)} y={yy + 4} width={x(t1) - x(0)} height={6} />
            {ivs.map((q, j) => (
              <rect key={j} className="qbad" x={x(q.start_s) - 2} y={yy} width={Math.max(4, x(q.end_s) - x(q.start_s))} height={14}>
                <title>
                  {k}: {q.start_s.toFixed(2)}–{q.end_s.toFixed(2)} s
                </title>
              </rect>
            ))}
          </g>
        );
      })}
      {Array.from({ length: Math.floor(t1) + 1 }, (_, s) => (
        <text key={s} className="tick" x={x(s)} y={H - 4}>
          {s}
        </text>
      ))}
      <line className="cursor" x1={x(t)} x2={x(t)} y1={0} y2={H - 16} />
    </svg>
  );
}
