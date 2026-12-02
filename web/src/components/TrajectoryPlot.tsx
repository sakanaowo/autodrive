import { useT } from "../i18n";
import { useReportFormatting } from "../panel/reportFormatting";
import { MediaCaption } from "./ColorLegend";

type Pt = number[];

interface Props {
  history: Pt[];
  future: Pt[];
  /** Future decoded from the 128 tokens (optional, drawn dashed). */
  decoded?: Pt[] | null;
  size?: number;
}

const STEP_S = 0.1;

/** Nice grid step (m) for a span. */
function gridStep(span: number): number {
  for (const s of [1, 2, 5, 10, 20, 50]) if (span / s <= 8) return s;
  return 100;
}

/** Top-down view in the t0 vehicle frame: x (forward) goes up, y (left) goes left, equal scale, ego at the origin. */
export default function TrajectoryPlot({ history, future, decoded, size = 380 }: Props) {
  const t = useT();
  const { formatValue } = useReportFormatting();
  const all = [[0, 0], ...history, ...future, ...(decoded ?? [])];
  const sx = (p: Pt) => -p[1]; // screen right = vehicle right = -y
  const sy = (p: Pt) => -p[0]; // screen down = -x
  const xs = all.map(sx), ys = all.map(sy);
  const pad = 14, margin = 28;
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const span = Math.max(maxX - minX, maxY - minY, 4);
  const scale = (size - 2 * margin) / span;
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  const X = (v: number) => size / 2 + (v - cx) * scale;
  const Y = (v: number) => size / 2 + (v - cy) * scale;
  const path = (pts: Pt[]) => pts.map((p, i) => `${i ? "L" : "M"}${X(sx(p)).toFixed(1)} ${Y(sy(p)).toFixed(1)}`).join(" ");
  const g = gridStep(span);
  const v: number[] = [], h: number[] = [];
  for (let k = Math.ceil((cx - span / 2) / g); k * g <= cx + span / 2; k++) v.push(k * g);
  for (let k = Math.ceil((cy - span / 2) / g); k * g <= cy + span / 2; k++) h.push(k * g);
  const end = future[future.length - 1];

  return (
    <figure className="trajplot">
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img"
        aria-label={t("data.trajectory")}>
        {v.map((k) => <line key={`v${k}`} className="plot-grid" x1={X(k)} x2={X(k)} y1={pad} y2={size - pad} />)}
        {h.map((k) => <line key={`h${k}`} className="plot-grid" y1={Y(k)} y2={Y(k)} x1={pad} x2={size - pad} />)}
        {v.map((k) => <text key={`vt${k}`} className="plot-axis" x={X(k)} y={size - 3} textAnchor="middle">y {formatValue(-k || 0, "m")}</text>)}
        {h.map((k) => <text key={`ht${k}`} className="plot-axis" x={2} y={Y(k) - 2}>x {formatValue(-k || 0, "m")}</text>)}
        <path d={path(history)} className="traj-history" />
        <path d={path(future)} className="traj-future" />
        {decoded && <path d={path(decoded)} className="traj-decoded" />}
        {end && <circle cx={X(sx(end))} cy={Y(sy(end))} r={4} className="traj-end" />}
        {end && <text x={X(sx(end)) + 7} y={Y(sy(end)) + 4} className="plot-value">{formatValue(future.length * STEP_S, "s")}</text>}
        <path d={`M${X(0)} ${Y(0) - 9} L${X(0) + 6} ${Y(0) + 6} L${X(0) - 6} ${Y(0) + 6} Z`} className="traj-ego" />
      </svg>
      <MediaCaption items={[
        { label: t("data.sample_past"), color: "var(--muted)" },
        { label: t("data.trajectory_future"), color: "var(--ok)" },
        ...(decoded ? [{ label: t("data.trajectory_decoded"), color: "var(--tone-3)", mark: "dashed" as const }] : []),
        { label: t("data.trajectory_ego"), color: "var(--accent)" },
      ]} />
    </figure>
  );
}
