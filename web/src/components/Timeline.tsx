import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import { useElementWidth } from "../hooks";
import { useT } from "../i18n";
import { useReportFormatting } from "../panel/reportFormatting";
import { LegendItems } from "./ColorLegend";

/** Horizontal layout shared with plots drawn on the same time axis (see T2View). */
export const LABEL_W = 136;
export const PAD_R = 14;

export interface LaneSegment { start_s: number; end_s: number; label: string; title?: string }
export interface LaneTick { t_s: number; label?: string; title?: string; muted?: boolean }
export interface TimelineLane {
  key: string;
  title: string;
  /** Colour family (CSS `tl-tone-<n>`). */
  tone?: number;
  segments?: LaneSegment[];
  ticks?: LaneTick[];
  mutedLabel?: string;
}

interface Props { lanes: TimelineLane[]; durationS: number; cursorS: number; onSeek: (t: number) => void }

const ROW_H = 26;
const TOP = 18;
const AXIS_H = 22;
const CHAR_W = 6.4;

const axisHeight = (lanes: number) => TOP + lanes * ROW_H + AXIS_H;

export function TimelineLoading({ lanes }: { lanes: number }) {
  const t = useT();
  return (
    <div className="timeline-loading muted" style={{ minHeight: axisHeight(lanes) + 24 }} role="status">
      {t("panel.loading")}
    </div>
  );
}

function fitLabel(label: string, px: number): string {
  const max = Math.floor((px - 8) / CHAR_W);
  if (max < 2) return "";
  return label.length <= max ? label : `${label.slice(0, max - 1)}…`;
}

export function axisStep(plotW: number, durationS: number): number {
  return [0.5, 1, 2, 5, 10, 20, 60].find((s) => (plotW / durationS) * s >= 44) ?? 60;
}

/** Ticks at the same time are drawn once, their titles joined. */
function groupTicks(ticks: LaneTick[]): LaneTick[] {
  const out: LaneTick[] = [];
  for (const k of [...ticks].sort((a, b) => a.t_s - b.t_s)) {
    const prev = out[out.length - 1];
    if (prev && Math.abs(prev.t_s - k.t_s) < 1e-3 && !!prev.muted === !!k.muted) {
      prev.title = [prev.title, k.title].filter(Boolean).join("\n");
    } else out.push({ ...k });
  }
  return out;
}

/** Drops a tick's label when it would run into the previous label (the tooltip still has it). */
function spaceLabels(ticks: LaneTick[], x: (t: number) => number): LaneTick[] {
  let lastEnd = -Infinity;
  return ticks.map((k) => {
    if (!k.label) return k;
    const x0 = x(k.t_s) + 5;
    if (x0 < lastEnd + 4) return { ...k, label: undefined };
    lastEnd = x0 + k.label.length * CHAR_W;
    return k;
  });
}

export default function Timeline({ lanes, durationS, cursorS, onSeek }: Props) {
  const t = useT();
  const { formatValue } = useReportFormatting();
  const wrap = useRef<HTMLDivElement>(null);
  const width = useElementWidth(wrap);
  const plotW = Math.max(width - LABEL_W - PAD_R, 1);
  const height = axisHeight(lanes.length);
  const x = (t: number) => LABEL_W + (Math.min(Math.max(t, 0), durationS) / (durationS || 1)) * plotW;
  const clampT = (t: number) => Math.min(Math.max(t, 0), durationS);

  const seekFrom = (e: PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    onSeek(clampT(((e.clientX - r.left - LABEL_W) / plotW) * durationS));
  };
  const onDown = (e: PointerEvent<SVGSVGElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    seekFrom(e);
  };
  const onMove = (e: PointerEvent<SVGSVGElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) seekFrom(e);
  };
  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    const d = e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0;
    if (!d) return;
    e.preventDefault();
    onSeek(clampT(cursorS + d * (e.shiftKey ? 1 : 0.1)));
  };

  const step = axisStep(plotW, durationS);
  const axisTicks: number[] = [];
  for (let t = 0; t <= durationS + 1e-9; t += step) axisTicks.push(t);
  const cx = x(cursorS);
  const axisY = TOP + lanes.length * ROW_H;

  return (
    <div className="timeline" ref={wrap}>
      {width > 0 && (
        <svg width={width} height={height} tabIndex={0} role="slider" aria-label={t("data.timeline_time")}
          aria-valuemin={0} aria-valuemax={durationS} aria-valuenow={Number(cursorS.toFixed(2))}
          onPointerDown={onDown} onPointerMove={onMove} onKeyDown={onKey}>
          {lanes.map((lane, i) => {
            const y = TOP + i * ROW_H;
            return (
              <g key={lane.key} className={`tl-tone-${lane.tone ?? 0}`}>
                <rect className="tl-row" x={LABEL_W} y={y + 2} width={plotW} height={ROW_H - 4} rx={3} />
                <text className="tl-lane-title" x={LABEL_W - 8} y={y + ROW_H / 2} textAnchor="end" dominantBaseline="central">
                  {lane.title}
                </text>
                {(lane.segments ?? []).map((s, j) => {
                  const x0 = x(s.start_s);
                  const w = Math.max(x(s.end_s) - x0, 2);
                  return (
                    <g key={j} className={j % 2 ? "tl-seg alt" : "tl-seg"}>
                      <title>{s.title ?? `${s.label} · ${formatValue(s.start_s, "s")} – ${formatValue(s.end_s, "s")}`}</title>
                      <rect x={x0} y={y + 3} width={w} height={ROW_H - 6} rx={3} />
                      <text x={x0 + 5} y={y + ROW_H / 2} dominantBaseline="central">{fitLabel(s.label, w)}</text>
                    </g>
                  );
                })}
                {spaceLabels(groupTicks(lane.ticks ?? []), x).map((k, j) => (
                  <g key={`k${j}`} className={k.muted ? "tl-tick muted" : "tl-tick"}>
                    <title>{k.title ?? formatValue(k.t_s, "s")}</title>
                    <line x1={x(k.t_s)} x2={x(k.t_s)} y1={y + 3} y2={y + ROW_H - 3} />
                    <path d={`M${x(k.t_s) - 5},${y + 3} L${x(k.t_s) + 5},${y + 3} L${x(k.t_s)},${y + 10} Z`} />
                    {k.label && <text x={x(k.t_s) + 5} y={y + ROW_H - 7}>{k.label}</text>}
                  </g>
                ))}
              </g>
            );
          })}
          <g className="tl-axis">
            <line x1={LABEL_W} x2={LABEL_W + plotW} y1={axisY + 2} y2={axisY + 2} />
            {axisTicks.map((time) => (
              <g key={time}>
                <line x1={x(time)} x2={x(time)} y1={axisY + 2} y2={axisY + 6} />
                <text x={x(time)} y={axisY + 17} textAnchor="middle">{formatValue(time, "")}</text>
              </g>
            ))}
            <text x={LABEL_W - 8} y={axisY + 17} textAnchor="end">{t("data.second")}</text>
          </g>
          <g className="tl-cursor">
            <line x1={cx} x2={cx} y1={TOP - 4} y2={axisY + 2} />
            <path d={`M${cx - 6},${TOP - 14} L${cx + 6},${TOP - 14} L${cx + 6},${TOP - 7} L${cx},${TOP - 2} L${cx - 6},${TOP - 7} Z`} />
            <text x={cx + (cx > LABEL_W + plotW - 70 ? -10 : 10)} y={TOP - 6}
              textAnchor={cx > LABEL_W + plotW - 70 ? "end" : "start"}>{formatValue(cursorS, "s")}</text>
          </g>
        </svg>
      )}
      <div className="color-legend"><LegendItems items={[
        { label: t("data.timeline_cursor"), color: "var(--err)" },
        ...lanes.map((lane) => ({ label: lane.title, color: `var(--tone-${lane.tone ?? 0})` })),
        ...lanes.flatMap((lane) => lane.mutedLabel ? [{ label: lane.mutedLabel, color: "var(--muted)", mark: "dashed" as const }] : []),
      ]} /></div>
    </div>
  );
}
