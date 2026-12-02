import { fileUrl } from "../api";
import CameraGrid from "../components/CameraGrid";
import { MediaCaption } from "../components/ColorLegend";
import Timeline from "../components/Timeline";
import { useRunJson } from "../hooks";
import { useT } from "../i18n";
import { findFile, useClipView, useDataFormatting, ViewStatus, type StepViewProps } from "./common";

interface Checks {
  samples?: { t0_s: number; ok: boolean }[];
  calib?: { camera: string; times: { t_s: number; lidar_dt_ms: number; points_in_image: number }[] };
}
interface Quality { intervals?: { kind: string; camera?: string; start_us: number; end_us: number }[] }

export default function T1View({ runId, clip, files }: StepViewProps) {
  const t = useT();
  const format = useDataFormatting();
  const { tl, error, cursor, setCursor } = useClipView(runId, clip);
  const checks = useRunJson<Checks>(runId, findFile(files, /\/checks\/checks\.json$/)?.path ?? null).data;
  const quality = useRunJson<Quality>(runId, findFile(files, /\/quality\.json$/)?.path ?? null).data;
  const calibs = files.flatMap((file) => {
    const match = /\/checks\/calib_([\d.]+)s\.jpg$/.exec(file.path);
    return match ? [{ path: file.path, time: Number(match[1]) }] : [];
  }).sort((a, b) => a.time - b.time);
  const projection = calibs.reduce<(typeof calibs)[number] | undefined>((best, item) =>
    !best || Math.abs(item.time - cursor) < Math.abs(best.time - cursor) ? item : best, undefined);
  const facts = projection && checks?.calib?.times.find((item) => Math.abs(item.t_s - projection.time) < 0.05);
  const caption = t("data.lidar", { camera: checks?.calib?.camera ?? "CAM_P_F" });

  if (!tl) return <ViewStatus error={error} />;
  const gaps = (quality?.intervals ?? []).map((interval) => ({
    start_s: interval.start_us / 1e6,
    end_s: interval.end_us / 1e6,
    label: [t(`data.quality.${interval.kind}`), interval.camera].filter(Boolean).join(" "),
  }));

  return (
    <section className="view">
      <Timeline durationS={tl.duration_s} cursorS={cursor} onSeek={setCursor}
        lanes={[{ key: "quality", title: t("data.quality"), tone: 5, segments: gaps }]} />
      <CameraGrid runId={runId} clip={clip} cameras={tl.cameras} tS={cursor} />

      {!!checks?.samples?.length && (
        <div className="calibration-times">
          {checks.samples.map((sample) => (
            <button key={sample.t0_s} type="button" className={`chip ${sample.ok ? "chip-ok" : "chip-err"}`}
              onClick={() => setCursor(sample.t0_s)}>
              t0 {format(sample.t0_s, "s")} · {t(sample.ok ? "panel.passed" : "panel.failed")}
            </button>
          ))}
        </div>
      )}

      {projection && (
        <>
          <label className="data-clip">
            {t("data.calibration_frame")}
            <select value={projection.time} onChange={(event) => setCursor(Number(event.target.value))}>
              {calibs.map((item) => <option key={item.path} value={item.time}>{format(item.time, "s")}</option>)}
            </select>
          </label>
          <figure className="plain calibration-image">
            <img src={fileUrl(runId, projection.path)} loading="lazy" alt={caption} />
            <MediaCaption items={[{ label: t("data.lidar_legend") }]} />
          </figure>
          {facts && <p className="muted">
            {t("data.lidar_offset", { offset: format(facts.lidar_dt_ms, "ms") })} · {t("data.lidar_points", { count: format(facts.points_in_image, "count") })}
          </p>}
        </>
      )}
    </section>
  );
}
