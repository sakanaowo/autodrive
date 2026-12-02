import type { FileInfo, KeyframeSource, Segment, Timeline } from "../api";
import type { LaneSegment, TimelineLane } from "../components/Timeline";
import { useCursor, useTimeline } from "../hooks";
import { useT } from "../i18n";
import { useReportFormatting } from "../panel/reportFormatting";

export interface StepViewProps {
  runId: string;
  clip: string;
  itemKey?: string | null;
  onSelectItem?: (key: string, replace?: boolean) => void;
  files: FileInfo[];
  revision?: number;
  noResult?: boolean;
  onSaved?: () => void;
  onRun?: () => void;
  runDisabledReason?: string;
}

export const findFile = (files: FileInfo[], re: RegExp) => files.find((f) => re.test(f.path));

export function useDataFormatting() {
  const { formatValue } = useReportFormatting();
  return (value: number | null | undefined, unit: Parameters<typeof formatValue>[1] = "") =>
    value == null ? "—" : formatValue(value, unit);
}

export function useLanes() {
  const t = useT();
  const segmentLabels = (segments: Segment[], prefix: string): LaneSegment[] => segments.map((segment) => {
    const key = `data.meta_action.${prefix}.${segment.label}`;
    const label = t(key);
    return { ...segment, label: label === key ? segment.label : label };
  });

  return {
    metaLong: (tl: Timeline): TimelineLane => ({
      key: "meta_long", title: t("data.timeline.meta_long"), tone: 1, segments: segmentLabels(tl.lanes.meta_long, "long"),
    }),
    metaLat: (tl: Timeline): TimelineLane => ({
      key: "meta_lat", title: t("data.timeline.meta_lat"), tone: 2, segments: segmentLabels(tl.lanes.meta_lat, "lat"),
    }),
    cutIn: (tl: Timeline, title = t("data.timeline.cut_in")): TimelineLane => ({
      key: "cut_in", title, tone: 3, segments: tl.lanes.cut_in,
    }),
    human: (tl: Timeline): TimelineLane => ({
      key: "human_cut_in", title: t("data.timeline.human_cut_in"), tone: 4, segments: tl.lanes.human_cut_in,
    }),
  };
}

/** Timeline of the clip and the shared cursor, clamped to the clip. */
export function useClipView(runId: string, clip: string, revision?: number) {
  const { data: tl, error, errorCode } = useTimeline(runId, clip, revision);
  const [time, setCursor] = useCursor();
  const cursor = tl ? Math.min(time, tl.duration_s) : time;
  return { tl, error, errorCode, cursor, setCursor };
}

export function ViewStatus({ error, noResult }: { error?: string | null; noResult?: boolean }) {
  const t = useT();
  if (noResult) return <p className="muted">{t("panel.no_result")}</p>;
  return error
    ? <p className="error">{t("data.timeline_error", { error })}</p>
    : <p className="muted">{t("panel.loading")}</p>;
}

export function ClipIssues({ missing }: { missing: string[] }) {
  const t = useT();
  return (
    <ul className="clip-issues">
      {missing.map((issue) => {
        const cameras = /^(CAMERA\/CAM_P_\*) \(c\u00f3 (\d+)\/(\d+) camera\)$/.exec(issue);
        return <li key={issue}>{cameras
          ? t("data.raw_camera_count", { path: cameras[1], count: cameras[2], expected: cameras[3] })
          : <code>{issue}</code>}</li>;
      })}
    </ul>
  );
}

export function useKeyframeText() {
  const t = useT();
  const format = useDataFormatting();

  function sourceText(source: KeyframeSource): string {
    if (source.kind === "cut_in") {
      const track = source.track_id ?? "?";
      return source.side
        ? t("data.keyframe_cut_in_side", { track, side: t(`data.side.${source.side}`) })
        : t("data.keyframe_cut_in", { track });
    }
    const tag = (source.tag ?? source.kind).replace(/^ego\./, "");
    const key = `data.meta_action.${tag}`;
    const label = t(key);
    const span = source.start_s != null && source.end_s != null
      ? ` (${format(source.start_s)}–${format(source.end_s, "s")})` : "";
    return `${label === key ? tag : label}${span}`;
  }

  function statusText(status: string): string {
    const [reason, ...detail] = status.split(":");
    const key = `data.keyframe_status.${reason}`;
    const label = t(key, { detail: detail.join(":").trim() });
    return label === key ? status : label;
  }

  return { sourceText, statusText };
}
