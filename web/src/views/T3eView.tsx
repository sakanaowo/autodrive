import { useState } from "react";
import { videoUrl } from "../api";
import { MediaCaption } from "../components/ColorLegend";
import SyncedVideo from "../components/SyncedVideo";
import Timeline from "../components/Timeline";
import { useRunJson } from "../hooks";
import { useT } from "../i18n";
import ReportError from "../panel/ReportError";
import CutInLabelForm from "./CutInLabelForm";
import { findFile, useLanes, useDataFormatting, useClipView, ViewStatus, type StepViewProps } from "./common";

interface Span { start_s: number; end_s: number; track_id?: number }
interface Match { label: Span; pred: Span; tiou: number; d_start: number | null; d_end: number | null }
interface ClipScores { matches?: Match[]; false_positives?: Span[]; false_negatives?: Span[] }
interface Results { clips: Record<string, ClipScores> }

export default function T3eView({ runId, clip, files, revision = 0, noResult, onSaved, onRun, runDisabledReason }: StepViewProps) {
  const t = useT();
  const format = useDataFormatting();
  const lanes = useLanes();
  const [labelRevision, setLabelRevision] = useState(0);
  const { tl, errorCode, cursor, setCursor } = useClipView(runId, clip, labelRevision + revision);
  const video = files.find((file) => file.path.endsWith(`/label_videos/${clip}.mp4`));
  const resultPath = noResult ? null : findFile(files, /\/eval\/results\.json$/)?.path ?? null;
  const results = useRunJson<Results>(runId, resultPath, revision);
  const mine = results.data?.clips?.[clip];
  const span = (label: Span) => `${format(label.start_s)}–${format(label.end_s, "s")}`;

  return (
    <section className="view">
      <section className="data-block">
        <h3>{t("data.label_video")}</h3>
        {video ? (
          <figure className="data-media data-video">
            <SyncedVideo src={videoUrl(runId, video.path)} cursorS={cursor} onTime={setCursor} />
            <MediaCaption items={[{ label: t("data.label_video_legend"), color: "#e3c700" }]} />
          </figure>
        ) : <p className="muted">{t("data.t3e_no_video")}</p>}
      </section>
      <section className="data-block">
        <h3>{t("data.cut_in_timeline")}</h3>
        {tl ? <Timeline durationS={tl.duration_s} cursorS={cursor} onSeek={setCursor}
          lanes={[lanes.cutIn(tl), lanes.human(tl)]} />
          : errorCode ? <ReportError error={errorCode} messageKey="data.timeline_unavailable" />
          : !noResult && <ViewStatus />}
        {tl?.human_error && (tl.human_error_code
          ? <ReportError error={tl.human_error_code} messageKey="data.human_labels_unavailable" />
          : <p className="muted">{t("data.human_labels_unavailable")}</p>)}
      </section>
      {!tl?.human_error && <CutInLabelForm runId={runId} clip={clip} cursor={cursor}
        onSaved={() => { setLabelRevision((value) => value + 1); onSaved?.(); }}
        onRun={onRun} runDisabledReason={runDisabledReason} />}

      {results.errorCode && <ReportError error={results.errorCode} />}
      {mine && Boolean(mine.matches?.length || mine.false_positives?.length || mine.false_negatives?.length) && (
        <div className="data-table-scroll">
          <table className="grid">
            <caption>{t("data.match_caption")}</caption>
            <thead>
              <tr>
                <th>{t("panel.result")}</th><th>{t("data.human_label")}</th><th>{t("data.predicted_tag")}</th>
                <th>tIoU</th><th title={t("data.offset_hint")}>{t("data.start_offset")}</th>
                <th title={t("data.offset_hint")}>{t("data.end_offset")}</th>
              </tr>
            </thead>
            <tbody>
              {(mine.matches ?? []).map((match, index) => (
                <tr key={`m${index}`} className="clickable" onClick={() => setCursor(match.label.start_s)}>
                  <td>TP</td><td>{span(match.label)}</td>
                  <td>{span(match.pred)}{match.pred.track_id != null && ` (#${match.pred.track_id})`}</td>
                  <td>{format(match.tiou, "ratio")}</td><td>{format(match.d_start, "s")}</td><td>{format(match.d_end, "s")}</td>
                </tr>
              ))}
              {(mine.false_positives ?? []).map((pred, index) => (
                <tr key={`p${index}`} className="clickable" onClick={() => setCursor(pred.start_s)}>
                  <td>FP</td><td>—</td><td>{span(pred)}</td><td>—</td><td>—</td><td>—</td>
                </tr>
              ))}
              {(mine.false_negatives ?? []).map((label, index) => (
                <tr key={`n${index}`} className="clickable" onClick={() => setCursor(label.start_s)}>
                  <td>FN</td><td>{span(label)}</td><td>—</td><td>—</td><td>—</td><td>—</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
