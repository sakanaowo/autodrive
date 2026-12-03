import { useRef } from "react";
import Timeline, { axisStep, LABEL_W, PAD_R } from "../components/Timeline";
import { MediaCaption } from "../components/ColorLegend";
import { useT } from "../i18n";
import { useElementWidth } from "../hooks";
import { useLanes, useClipView, useDataFormatting, ViewStatus, type StepViewProps } from "./common";

interface Series { title: string; unit: "mps" | "deg"; values: number[]; tone: number }

const PLOT_H = 110;

/** Line plots on the timeline's x axis (same label column and right padding). */
function EgoPlot({ t, series, durationS, cursorS }: { t: number[]; series: Series[]; durationS: number; cursorS: number }) {
  const text = useT();
  const format = useDataFormatting();
  const wrap = useRef<HTMLDivElement>(null);
  const width = useElementWidth(wrap);
  const plotW = Math.max(width - LABEL_W - PAD_R, 1);
  const x = (v: number) => LABEL_W + (v / (durationS || 1)) * plotW;
  const found = t.findIndex((v) => v >= cursorS);
  const i = found < 0 ? t.length - 1 : found;
  const step = axisStep(plotW, durationS);
  const grid: number[] = [];
  for (let v = 0; v <= durationS + 1e-9; v += step) grid.push(v);

  return (
    <div className="egoplot" ref={wrap}>
      {width > 0 && series.filter((s) => s.values.length).map((s) => {
        const lo = Math.min(...s.values), hi = Math.max(...s.values);
        const pad = (hi - lo) * 0.08 || 1;
        const y = (v: number) => 6 + (1 - (v - (lo - pad)) / (hi - lo + 2 * pad)) * (PLOT_H - 12);
        const d = s.values.map((v, k) => `${k ? "L" : "M"}${x(t[k]).toFixed(1)},${y(v).toFixed(1)}`).join("");
        return (
          <figure className="data-media" key={s.title}>
            <svg width={width} height={PLOT_H} role="img" aria-label={s.title} className={`tl-tone-${s.tone}`}>
              <rect className="tl-row" x={LABEL_W} y={2} width={plotW} height={PLOT_H - 4} rx={3} />
              {grid.map((g) => <line key={g} className="plot-grid" x1={x(g)} x2={x(g)} y1={2} y2={PLOT_H - 2} />)}
              <text className="tl-lane-title" x={LABEL_W - 8} y={18} textAnchor="end">{s.title}</text>
              <text className="plot-value" x={LABEL_W - 8} y={38} textAnchor="end">{format(s.values[i], s.unit)}</text>
              <text className="plot-axis" x={LABEL_W + 4} y={y(hi) + 12}>{text("data.max", { value: format(hi) })}</text>
              <text className="plot-axis" x={LABEL_W + 4} y={y(lo) - 4}>{text("data.min", { value: format(lo) })}</text>
              <path className="plot-line" d={d} />
              <line className="plot-cursor" x1={x(cursorS)} x2={x(cursorS)} y1={2} y2={PLOT_H - 2} />
              <circle className="plot-dot" cx={x(t[i])} cy={y(s.values[i])} r={4} />
            </svg>
            <MediaCaption items={[
              { label: s.title, color: `var(--tone-${s.tone})` },
              { label: text("data.timeline_cursor"), color: "var(--err)" },
            ]} />
          </figure>
        );
      })}
    </div>
  );
}

/** T2: ego speed and heading over time, under the longitudinal / lateral meta-action lanes. */
export default function T2View({ runId, clip }: StepViewProps) {
  const t = useT();
  const lanes = useLanes();
  const { tl, error, cursor, setCursor } = useClipView(runId, clip);
  if (!tl) return <ViewStatus error={error} />;
  return (
    <section className="view">
      <section className="data-block">
        <h3>{t("data.meta_action_timeline")}</h3>
        <Timeline durationS={tl.duration_s} cursorS={cursor} onSeek={setCursor} lanes={[lanes.metaLong(tl), lanes.metaLat(tl)]} />
      </section>
      <section className="data-block">
        <h3>{t("data.ego_motion")}</h3>
        <EgoPlot t={tl.ego.t_s} durationS={tl.duration_s} cursorS={cursor} series={[
          { title: t("data.speed"), unit: "mps", values: tl.ego.speed_mps, tone: 1 },
          { title: t("data.yaw"), unit: "deg", values: tl.ego.yaw_deg, tone: 2 },
        ]} />
      </section>
    </section>
  );
}
