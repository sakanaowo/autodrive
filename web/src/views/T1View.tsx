import { fileUrl } from "../api";
import CameraGrid from "../components/CameraGrid";
import { MediaCaption } from "../components/ColorLegend";
import Timeline, { TimelineLoading } from "../components/Timeline";
import { useRunJson } from "../hooks";
import { useT } from "../i18n";
import ReportError from "../panel/ReportError";
import { findFile, useClipView, useDataFormatting, ViewStatus, type StepViewProps } from "./common";
import ImageFrame from "../components/ImageFrame";

interface Checks {
  samples?: { t0_s: number; ok: boolean }[];
  calib?: { camera: string; times: { t_s: number; lidar_dt_ms: number; points_in_image: number }[] } | string;
}
interface Quality { intervals?: { kind: string; camera?: string; start_us: number; end_us: number }[] }

const QUALITY_LANES = [
  { key: "nav_poor", tone: 6 },
  { key: "speed_mismatch", tone: 3 },
  { key: "camera_gap", tone: 2 },
];

export default function T1View({ runId, clip, files }: StepViewProps) {
  const t = useT();
  const format = useDataFormatting();
  const { tl, error, cursor, setCursor } = useClipView(runId, clip);
  const checks = useRunJson<Checks>(runId, findFile(files, /\/checks\/checks\.json$/)?.path ?? null).data;
  const qualityPath = findFile(files, /\/quality\.json$/)?.path ?? null;
  const quality = useRunJson<Quality>(runId, qualityPath);
  const calibs = files.flatMap((file) => {
    const match = /\/checks\/calib_([\d.]+)s\.jpg$/.exec(file.path);
    return match ? [{ path: file.path, time: Number(match[1]) }] : [];
  }).sort((a, b) => a.time - b.time);
  const projection = calibs.reduce<(typeof calibs)[number] | undefined>((best, item) =>
    !best || Math.abs(item.time - cursor) < Math.abs(best.time - cursor) ? item : best, undefined);
  const calib = typeof checks?.calib === "object" ? checks.calib : undefined;
  const facts = projection && calib?.times.find((item) => Math.abs(item.t_s - projection.time) < 0.05);
  const caption = t("data.lidar", { camera: t(`data.camera.${calib?.camera.replace(/^CAM_P_/, "") ?? "F"}`) });

  if (!tl) return error ? <ViewStatus error={error} /> : (
    <section className="data-block">
      <h3>{t("data.quality_over_time")}</h3>
      <TimelineLoading lanes={QUALITY_LANES.length} />
    </section>
  );
  const intervals = quality.data?.intervals ?? [];
  const lanes = QUALITY_LANES.map(({ key, tone }) => ({
    key, tone, title: t(`data.quality.${key}`),
    segments: intervals.filter((interval) => interval.kind === key).map((interval) => {
      const title = t(`data.quality.${key}`);
      return {
        start_s: interval.start_us / 1e6,
        end_s: interval.end_us / 1e6,
        label: interval.camera ? `${title} · ${t(`data.camera.${interval.camera.replace(/^CAM_P_/, "")}`)}` : title,
      };
    }),
  }));

  return (
    <section className="view">
      <section className="data-block">
        <h3>{t("data.quality_over_time")}</h3>
        {quality.data ? <Timeline durationS={tl.duration_s} cursorS={cursor} onSeek={setCursor} lanes={lanes} />
          : quality.errorCode ? <ReportError error={quality.errorCode} messageKey="data.quality_unavailable" />
          : qualityPath ? <TimelineLoading lanes={lanes.length} />
          : <p className="muted">{t("data.quality_unavailable")}</p>}
        {!!checks?.samples?.length && (
          <div className="sample-check-times" role="group" aria-label={t("data.sample_check_times")}>
            <span className="muted">{t("data.sample_check_times")}</span>
            {checks.samples.map((sample) => (
              <button key={sample.t0_s} type="button" className={`chip ${sample.ok ? "chip-ok" : "chip-err"}`}
                aria-pressed={Math.abs(cursor - sample.t0_s) < 0.01}
                onClick={() => setCursor(sample.t0_s)}>
                {format(sample.t0_s, "s")} · {t(sample.ok ? "panel.passed" : "panel.failed")}
              </button>
            ))}
          </div>
        )}
      </section>

      <section className="data-block">
        <h3>{t("data.camera_images", { count: tl.cameras.length })}</h3>
        <CameraGrid runId={runId} clip={clip} cameras={tl.cameras} tS={cursor} />
      </section>

      <section className="data-block">
        <h3>{t("data.calibration_check")}</h3>
        {projection ? <>
          <label className="data-clip">
            {t("data.calibration_time")}
            <select value={projection.time} onChange={(event) => setCursor(Number(event.target.value))}>
              {calibs.map((item) => <option key={item.path} value={item.time}>{format(item.time, "s")}</option>)}
            </select>
          </label>
          <figure className="plain calibration-image">
            <ImageFrame src={fileUrl(runId, projection.path)} alt={caption} />
            <MediaCaption items={[
              { label: t("data.lidar_depth"), mark: "gradient" },
              { label: t("data.lidar_lane"), color: "#00b600" },
            ]} />
          </figure>
          {facts && <p className="muted">
            {t("data.lidar_offset", { offset: format(facts.lidar_dt_ms, "ms") })} · {t("data.lidar_points", { count: format(facts.points_in_image, "count") })}
          </p>}
        </> : <ViewStatus noResult />}
      </section>
    </section>
  );
}
