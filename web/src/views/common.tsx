import type { ReactNode } from "react";
import type { FileInfo, KeyframeSource, Segment, Timeline } from "../api";
import type { LaneSegment, TimelineLane } from "../components/Timeline";
import { useCursor, useTimeline } from "../hooks";

export interface StepViewProps { runId: string; clip: string; files: FileInfo[]; /** a view that starts a job tells the page to reload when it ends */ onFinished?: () => void }

export const findFile = (files: FileInfo[], re: RegExp) => files.find((f) => re.test(f.path)) ?? null;

const segs = (xs: Segment[]): LaneSegment[] => xs.map((s) => ({ ...s }));

export const lanes = {
  metaLong: (tl: Timeline): TimelineLane => ({ key: "meta_long", title: "Meta-action dọc", tone: 1, segments: segs(tl.lanes.meta_long) }),
  metaLat: (tl: Timeline): TimelineLane => ({ key: "meta_lat", title: "Meta-action ngang", tone: 2, segments: segs(tl.lanes.meta_lat) }),
  cutIn: (tl: Timeline, title = "Cut-in (máy)"): TimelineLane => ({ key: "cut_in", title, tone: 3, segments: segs(tl.lanes.cut_in) }),
  human: (tl: Timeline): TimelineLane => ({ key: "human_cut_in", title: "Cut-in (người)", tone: 4, segments: segs(tl.lanes.human_cut_in) }),
};

/** Timeline of the clip and the shared cursor, clamped to the clip. */
export function useClipView(runId: string, clip: string) {
  const { data: tl, error } = useTimeline(runId, clip);
  const [t, setT] = useCursor();
  const cursor = tl ? Math.min(t, tl.duration_s) : t;
  return { tl, error, cursor, setCursor: setT };
}

export function ViewStatus({ error, children }: { error: string | null; children?: ReactNode }) {
  if (error) return <p className="error">Không tải được timeline của clip: {error}</p>;
  return <p className="muted">{children ?? "Đang tải timeline..."}</p>;
}

export const num = (v: number | null | undefined, digits = 2) => (v == null ? "–" : v.toFixed(digits));

export function sourceText(s: KeyframeSource): string {
  if (s.kind === "cut_in") return `cut-in #${s.track_id ?? "?"}${s.side ? ` từ bên ${s.side === "right" ? "phải" : "trái"}` : ""}`;
  const span = s.start_s != null && s.end_s != null ? ` (${num(s.start_s)}–${num(s.end_s)} s)` : "";
  return `${(s.tag ?? s.kind).replace(/^ego\./, "")}${span}`;
}

export function statusText(status: string): string {
  if (status === "ok") return "dùng";
  if (status === "outside_window") return "ngoài cửa sổ: không đủ lịch sử hoặc tương lai quanh t0";
  if (status.startsWith("invalid_sample")) return `mẫu không hợp lệ (${status.replace(/^invalid_sample:\s*/, "")})`;
  if (status.startsWith("frames:")) return `thiếu frame (${status.replace(/^frames:\s*/, "")})`;
  return status;
}
