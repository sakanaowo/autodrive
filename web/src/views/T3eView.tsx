import { clipLabel, videoUrl } from "../api";
import SyncedVideo from "../components/SyncedVideo";
import Timeline from "../components/Timeline";
import { useRunJson } from "../hooks";
import CutInLabelForm from "./CutInLabelForm";
import { findFile, lanes, num, useClipView, ViewStatus, type StepViewProps } from "./common";

interface Span { start_s: number; end_s: number; track_id?: number; note?: string }
interface Match { label: Span; pred: Span; tiou: number; d_start: number | null; d_end: number | null }
interface Scores {
  tp: number; fp: number; fn: number; precision: number | null; recall: number | null;
  matches: Match[]; false_positives: Span[]; false_negatives: Span[];
}
interface ClipScores extends Partial<Scores> { labeled?: boolean; labels?: number; preds?: number }
interface Results { tag: string; min_tiou: number; total: Scores; clips: Record<string, ClipScores>; unlabeled?: string[] }

const span = (s: Span) => `${num(s.start_s)}–${num(s.end_s)} s`;

function ScoreRow({ name, s }: { name: string; s: Partial<Scores> }) {
  return (
    <tr>
      <th>{name}</th><td>{s.tp ?? "–"}</td><td>{s.fp ?? "–"}</td><td>{s.fn ?? "–"}</td>
      <td>{num(s.precision)}</td><td>{num(s.recall)}</td>
    </tr>
  );
}

/** T3e: machine tags against human labels on one timeline, with the label video and the scores. */
export default function T3eView({ runId, clip, files, onFinished }: StepViewProps) {
  const { tl, error, cursor, setCursor } = useClipView(runId, clip);
  const video = files.find((f) => f.path.endsWith(`/label_videos/${clip}.mp4`)) ?? null;
  const res = useRunJson<Results>(runId, findFile(files, /\/eval\/results\.json$/)?.path ?? null).data;

  if (!tl) return <ViewStatus error={error} />;
  const mine = res?.clips[clip];
  const unlabeled = res ? res.unlabeled ?? Object.keys(res.clips).filter((c) => res.clips[c].labeled === false) : [];

  return (
    <section className="view">
      <div className="media-pair">
        {video ? <SyncedVideo src={videoUrl(runId, video.path)} cursorS={cursor} onTime={setCursor} />
          : <p className="muted">Chưa có video nhãn cho clip này.</p>}
        {res && (
          <div>
            <h2 className="first">Điểm ({res.tag}, tIoU tối thiểu {res.min_tiou})</h2>
            <table className="grid">
              <thead><tr><th></th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th></tr></thead>
              <tbody>
                <ScoreRow name="Tổng" s={res.total} />
                {mine && <ScoreRow name={`Clip ${clipLabel(clip)}`} s={mine} />}
              </tbody>
            </table>
            {mine?.labeled === false && <p className="muted">Clip này chưa gán nhãn người: không tính vào điểm.</p>}
            <h2>Chưa gán nhãn (không tính)</h2>
            {unlabeled.length ? <ul>{unlabeled.map((c) => <li key={c} title={c}>{clipLabel(c)}</li>)}</ul>
              : <p className="muted">Không có: mọi clip đã gán nhãn.</p>}
          </div>
        )}
      </div>
      <Timeline durationS={tl.duration_s} cursorS={cursor} onSeek={setCursor}
        lanes={[lanes.cutIn(tl), lanes.human(tl)]} />
      {tl.human_error && <p className="muted">{tl.human_error}</p>}
      <CutInLabelForm runId={runId} clip={clip} cursor={cursor} onJobDone={onFinished} />

      {mine && (mine.matches?.length || mine.false_positives?.length || mine.false_negatives?.length) ? (
        <>
          <h2>So khớp trên clip {clipLabel(clip)}</h2>
          <table className="grid">
            <thead><tr><th>Kết quả</th><th>Nhãn người</th><th>Tag máy</th><th>tIoU</th><th>Lệch đầu</th><th>Lệch cuối</th></tr></thead>
            <tbody>
              {(mine.matches ?? []).map((m, k) => (
                <tr key={`m${k}`} className="clickable" onClick={() => setCursor(m.label.start_s)}>
                  <td>TP</td><td>{span(m.label)}</td><td>{span(m.pred)}{m.pred.track_id != null && ` (#${m.pred.track_id})`}</td>
                  <td>{num(m.tiou)}</td><td>{num(m.d_start)} s</td><td>{num(m.d_end)} s</td>
                </tr>
              ))}
              {(mine.false_positives ?? []).map((p, k) => (
                <tr key={`p${k}`} className="clickable" onClick={() => setCursor(p.start_s)}>
                  <td>FP</td><td>–</td><td>{span(p)}</td><td>–</td><td>–</td><td>–</td>
                </tr>
              ))}
              {(mine.false_negatives ?? []).map((n, k) => (
                <tr key={`n${k}`} className="clickable" onClick={() => setCursor(n.start_s)}>
                  <td>FN</td><td>{span(n)}</td><td>–</td><td>–</td><td>–</td><td>–</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted">Lệch = tag máy trừ nhãn người (âm: máy sớm hơn).</p>
        </>
      ) : null}
    </section>
  );
}
