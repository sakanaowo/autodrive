import { fileUrl, videoUrl } from "../api";
import { MediaCaption } from "../components/ColorLegend";
import SyncedVideo from "../components/SyncedVideo";
import Timeline from "../components/Timeline";
import { useRunJsonl } from "../hooks";
import { useT } from "../i18n";
import ReportError from "../panel/ReportError";
import { findFile, useLanes, useDataFormatting, useClipView, ViewStatus, type StepViewProps } from "./common";
import ImageFrame from "../components/ImageFrame";

interface CutInTag {
  tag: string; start_s: number; end_s: number; confidence?: number;
  attributes?: { track_id?: number; cls?: string; side?: string; enter_s?: number; min_ttc_s?: number; start_observed?: boolean };
}

/** T3: annotated front video, synchronized cut-in lane, and lateral-distance plot. */
export default function T3View({ runId, clip, files }: StepViewProps) {
  const t = useT();
  const format = useDataFormatting();
  const lanes = useLanes();
  const { tl, errorCode, cursor, setCursor } = useClipView(runId, clip);
  const video = findFile(files, /\/cut_in\/annotated\.mp4$/);
  const lateral = findFile(files, /\/cut_in\/lateral\.png$/);
  const tagFile = useRunJsonl<CutInTag>(runId, findFile(files, /\/cut_in\/tags\.jsonl$/)?.path ?? null);
  const tags = tagFile.data?.filter((tag) => tag.tag === "cut_in") ?? [];

  if (!tl) return errorCode
    ? <ReportError error={tagFile.errorCode ?? errorCode} messageKey="data.timeline_unavailable" />
    : <ViewStatus />;

  return (
    <section className="view">
      <div className={lateral ? "media-pair" : "data-video"}>
        <section className="data-block">
          <h3>{t("data.front_video")}</h3>
          {video ? (
            <figure className="data-media">
              <SyncedVideo src={videoUrl(runId, video.path)} cursorS={cursor} onTime={setCursor} />
              <MediaCaption items={[
                { label: t("data.t3_video_legend"), color: "#f00" },
                { label: t("data.t3_track_legend"), color: "#fff" },
                { label: t("data.t3_lane_legend"), color: "#00b600" },
              ]} />
            </figure>
          ) : <p className="muted">{t("data.no_video")}</p>}
        </section>
        {lateral && (
          <section className="data-block">
            <h3>{t("data.lateral_distance")}</h3>
            <figure className="plain lateral-image">
              <ImageFrame src={fileUrl(runId, lateral.path)} alt={t("data.lateral_chart")} />
              <MediaCaption items={[
                { label: t("data.lateral_cut_in"), color: "#f00" },
                { label: t("data.lateral_lane"), color: "#dff0df" },
                { label: t("data.lateral_others") },
              ]} />
            </figure>
          </section>
        )}
      </div>
      <section className="data-block">
        <h3>{t("data.cut_in_timeline")}</h3>
        <Timeline durationS={tl.duration_s} cursorS={cursor} onSeek={setCursor}
          lanes={[lanes.metaLong(tl), lanes.metaLat(tl), lanes.cutIn(tl)]} />
      </section>

      {tagFile.errorCode && <ReportError error={tagFile.errorCode} />}
      {tags.length > 0 && (
        <section className="data-block">
          <h3>{t("data.cut_in_events")}</h3>
          <div className="data-table-scroll">
            <table className="grid">
              <thead>
                <tr>{["track", "side", "start", "enter", "end", "ttc", "confidence"].map((key) => <th key={key}>{t(`data.${key}`)}</th>)}</tr>
              </thead>
              <tbody>
                {tags.map((tag, index) => (
                  <tr key={index} className="clickable" onClick={() => setCursor(tag.start_s)}>
                    <td>#{tag.attributes?.track_id ?? "?"} {tag.attributes?.cls ?? ""}</td>
                    <td>{tag.attributes?.side ? t(`data.side.${tag.attributes.side}`) : "—"}</td>
                    <td>
                      {format(tag.start_s, "s")}
                      {tag.attributes?.start_observed === false && <span className="muted"> ({t("data.start_unobserved")})</span>}
                    </td>
                    <td>{format(tag.attributes?.enter_s, "s")}</td>
                    <td>{format(tag.end_s, "s")}</td>
                    <td>{format(tag.attributes?.min_ttc_s, "s")}</td>
                    <td>{format(tag.confidence)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </section>
  );
}
