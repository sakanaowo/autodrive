import { fileUrl, videoUrl } from "../api";
import SyncedVideo from "../components/SyncedVideo";
import Timeline from "../components/Timeline";
import { useRunJsonl } from "../hooks";
import { findFile, lanes, num, useClipView, ViewStatus, type StepViewProps } from "./common";

interface CutInTag {
  tag: string; start_s: number; end_s: number; confidence?: number; source?: string;
  attributes?: { track_id?: number; cls?: string; side?: string; enter_s?: number; min_ttc_s?: number; start_observed?: boolean };
}

/** T3: the tracker's annotated front video synced with the cut-in lane, and the lateral-distance plot. */
export default function T3View({ runId, clip, files }: StepViewProps) {
  const { tl, error, cursor, setCursor } = useClipView(runId, clip);
  const video = findFile(files, /\/cut_in\/annotated\.mp4$/);
  const lateral = findFile(files, /\/cut_in\/lateral\.png$/);
  const tags = useRunJsonl<CutInTag>(runId, findFile(files, /\/cut_in\/tags\.jsonl$/)?.path ?? null).data;

  if (!tl) return <ViewStatus error={error} />;
  return (
    <section className="view">
      <div className="media-pair">
        {video ? <SyncedVideo src={videoUrl(runId, video.path)} cursorS={cursor} onTime={setCursor} />
          : <p className="muted">Chưa có video annotated.mp4.</p>}
        {lateral && (
          <figure className="plain">
            <img src={fileUrl(runId, lateral.path)} alt="Khoảng cách ngang của các xe tới làn ego theo thời gian" />
            <figcaption className="muted">Khoảng cách ngang tới làn ego theo thời gian (lateral.png)</figcaption>
          </figure>
        )}
      </div>
      <Timeline durationS={tl.duration_s} cursorS={cursor} onSeek={setCursor}
        lanes={[lanes.metaLong(tl), lanes.metaLat(tl), lanes.cutIn(tl)]} />

      <h2>Tag cut-in: {tags ? tags.filter((g) => g.tag === "cut_in").length : "…"}</h2>
      {tags && tags.length > 0 && (
        <table className="grid">
          <thead>
            <tr><th>Xe</th><th>Từ bên</th><th>Bắt đầu</th><th>Vào làn</th><th>Kết thúc</th><th>TTC nhỏ nhất</th><th>Độ tin cậy</th></tr>
          </thead>
          <tbody>
            {tags.filter((g) => g.tag === "cut_in").map((g, k) => (
              <tr key={k} className="clickable" onClick={() => setCursor(g.start_s)}>
                <td>#{g.attributes?.track_id ?? "?"} {g.attributes?.cls ?? ""}</td>
                <td>{g.attributes?.side === "right" ? "phải" : g.attributes?.side === "left" ? "trái" : "–"}</td>
                <td>{num(g.start_s)} s{g.attributes?.start_observed === false && <span className="muted"> (đã lệch từ khi xuất hiện)</span>}</td>
                <td>{num(g.attributes?.enter_s)} s</td>
                <td>{num(g.end_s)} s</td>
                <td>{num(g.attributes?.min_ttc_s)} s</td>
                <td>{num(g.confidence)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
