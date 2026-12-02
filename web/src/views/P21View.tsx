import { frameUrl, type Keyframe } from "../api";
import Timeline, { type TimelineLane } from "../components/Timeline";
import { MediaCaption } from "../components/ColorLegend";
import { useT } from "../i18n";
import { useDebounced } from "../hooks";
import { useLanes, useKeyframeText, useDataFormatting, useClipView, ViewStatus, type StepViewProps } from "./common";
import ImageFrame from "../components/ImageFrame";

const FRONT = "CAM_P_F";

/** P2.1: keyframe candidates (from meta-actions and cut-ins), the kept keyframes, and why the others were dropped. */
export default function P21View({ runId, clip }: StepViewProps) {
  const t = useT();
  const lanes = useLanes();
  const format = useDataFormatting();
  const { sourceText, statusText } = useKeyframeText();
  const { tl, error, cursor, setCursor } = useClipView(runId, clip);
  const frameT = useDebounced(Math.round(cursor * 100) / 100, 150);

  if (!tl) return <ViewStatus error={error} />;
  const kept = tl.lanes.keyframes;
  const all = tl.lanes.keyframe_candidates;
  const dropped = all.filter((k) => k.status !== "ok");
  // Candidates with no usable time all sit at 0: keep them off the lane, the table lists them
  const droppedOnLane = dropped.length > 1 && dropped.every((k) => k.t_s === 0) ? [] : dropped;

  const tickTitle = (keyframe: Keyframe) =>
    [`${format(keyframe.t_s, "s")} · ${statusText(keyframe.status)}`,
      ...keyframe.sources.map((source) => `• ${sourceText(source)}`)].join("\n");
  const caption = t("data.camera_at", { camera: t("data.camera.F"), time: format(frameT, "s") });
  const laneList: TimelineLane[] = [
    lanes.metaLong(tl), lanes.metaLat(tl), lanes.cutIn(tl, t("data.timeline.cut_in_t3")),
    {
      key: "candidates", title: t("data.candidate"), tone: 6, mutedLabel: t("data.dropped_marker"),
      ticks: [...kept.map((k) => ({ t_s: k.t_s, title: tickTitle(k) })),
        ...droppedOnLane.map((k) => ({ t_s: k.t_s, title: tickTitle(k), muted: true }))],
    },
    { key: "keyframes", title: t("data.keyframe"), tone: 3, ticks: kept.map((k) => ({ t_s: k.t_s, label: format(k.t_s), title: tickTitle(k) })) },
  ];

  return (
    <section className="view">
      <section className="data-block">
        <h3>{t("data.keyframe_timeline")}</h3>
        <Timeline durationS={tl.duration_s} cursorS={cursor} onSeek={setCursor} lanes={laneList} />
      </section>
      <div className="media-pair">
        <section className="data-block">
          <h3>{t("data.camera.F")}</h3>
          <figure className="plain">
            <ImageFrame src={frameUrl(runId, clip, FRONT, frameT, 960)} alt={caption} />
            <MediaCaption items={[{ label: t("data.camera_color") }]}>{caption}</MediaCaption>
          </figure>
        </section>
        <div>
          <h3>{t("data.keyframe")}</h3>
          <table className="grid">
            <thead><tr><th>t0</th><th>{t("data.keyframe_source")}</th></tr></thead>
            <tbody>
              {kept.map((k) => (
                <tr key={k.t_s} className={`clickable${Math.abs(cursor - k.t_s) < 0.03 ? " active" : ""}`} onClick={() => setCursor(k.t_s)}>
                  <td className="mono">{format(k.t_s, "s")}</td>
                  <td>
                    {k.sources.map((s, j) => <div key={j}>{sourceText(s)}</div>)}
                    {k.sources.length > 1 && <div className="muted">{t("data.keyframe_merged", { count: format(k.sources.length, "count") })}</div>}
                    {k.clamped_from_s != null && <div className="muted">{t("data.keyframe_clamped", { time: format(k.clamped_from_s, "s") })}</div>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <h3>{t("data.dropped")}</h3>
          {dropped.length ? (
            <table className="grid">
              <thead><tr><th>t</th><th>{t("data.keyframe_source")}</th><th>{t("data.reason")}</th></tr></thead>
              <tbody>
                {dropped.map((k, j) => (
                  <tr key={j} className="clickable" onClick={() => setCursor(k.t_s)}>
                    <td className="mono">{format(k.t_s, "s")}</td>
                    <td>{k.sources.map((s, i) => <div key={i}>{sourceText(s)}</div>)}</td>
                    <td>{statusText(k.status)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : <p className="muted">{t("panel.none")}</p>}
        </div>
      </div>
    </section>
  );
}
