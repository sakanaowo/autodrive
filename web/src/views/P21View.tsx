import { frameUrl, type Keyframe } from "../api";
import Timeline, { fmtS, type TimelineLane } from "../components/Timeline";
import { useDebounced } from "../hooks";
import { lanes, num, sourceText, statusText, useClipView, ViewStatus, type StepViewProps } from "./common";

const FRONT = "CAM_P_F";

const tickTitle = (k: Keyframe) =>
  [`${fmtS(k.t_s)}: ${statusText(k.status)}`, ...k.sources.map((s) => `• ${sourceText(s)}`)].join("\n");

/** P2.1: keyframe candidates (from meta-actions and cut-ins), the kept keyframes, and why the others were dropped. */
export default function P21View({ runId, clip }: StepViewProps) {
  const { tl, error, cursor, setCursor } = useClipView(runId, clip);
  const frameT = useDebounced(Math.round(cursor * 100) / 100, 150);

  if (!tl) return <ViewStatus error={error} />;
  const kept = tl.lanes.keyframes;
  const all = tl.lanes.keyframe_candidates;
  const dropped = all.filter((k) => k.status !== "ok");
  // Candidates with no usable time all sit at 0: keep them off the lane, the table lists them
  const droppedOnLane = dropped.length > 1 && dropped.every((k) => k.t_s === 0) ? [] : dropped;

  const laneList: TimelineLane[] = [
    lanes.metaLong(tl), lanes.metaLat(tl), lanes.cutIn(tl, "Cut-in (T3)"),
    {
      key: "candidates", title: "Ứng viên", tone: 6,
      ticks: [...kept.map((k) => ({ t_s: k.t_s, title: tickTitle(k) })),
        ...droppedOnLane.map((k) => ({ t_s: k.t_s, title: tickTitle(k), muted: true }))],
    },
    { key: "keyframes", title: "Keyframe", tone: 3, ticks: kept.map((k) => ({ t_s: k.t_s, label: num(k.t_s), title: tickTitle(k) })) },
  ];

  return (
    <section className="view">
      <h2>{kept.length} keyframe, {dropped.length} ứng viên bị bỏ</h2>
      <Timeline durationS={tl.duration_s} cursorS={cursor} onSeek={setCursor} lanes={laneList} />
      <div className="media-pair">
        <figure className="plain">
          <img src={frameUrl(runId, clip, FRONT, frameT, 960)} alt={`Camera trước tại ${frameT.toFixed(2)} s`} />
          <figcaption className="muted">Camera trước tại {fmtS(frameT)}</figcaption>
        </figure>
        <div>
          <h2 className="first">Keyframe</h2>
          <table className="grid">
            <thead><tr><th>t0</th><th>Từ đâu</th></tr></thead>
            <tbody>
              {kept.map((k) => (
                <tr key={k.t_s} className={`clickable${Math.abs(cursor - k.t_s) < 0.03 ? " active" : ""}`} onClick={() => setCursor(k.t_s)}>
                  <td className="mono">{fmtS(k.t_s)}</td>
                  <td>
                    {k.sources.map((s, j) => <div key={j}>{sourceText(s)}</div>)}
                    {k.sources.length > 1 && <div className="muted">gộp {k.sources.length} ứng viên gần nhau</div>}
                    {k.clamped_from_s != null && <div className="muted">dời từ {fmtS(k.clamped_from_s)} (đầu cửa sổ)</div>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <h2>Ứng viên bị bỏ</h2>
          {dropped.length ? (
            <table className="grid">
              <thead><tr><th>t</th><th>Từ đâu</th><th>Lý do</th></tr></thead>
              <tbody>
                {dropped.map((k, j) => (
                  <tr key={j} className="clickable" onClick={() => setCursor(k.t_s)}>
                    <td className="mono">{fmtS(k.t_s)}</td>
                    <td>{k.sources.map((s, i) => <div key={i}>{sourceText(s)}</div>)}</td>
                    <td>{statusText(k.status)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : <p className="muted">Không có.</p>}
        </div>
      </div>
    </section>
  );
}
