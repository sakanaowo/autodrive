export interface RunSummary { run_id: string; mode: string; clips: string[]; created: string | null }
export interface StepStatus { how: string | null; date: string | null; source: string | null; note: string | null }
export interface Step {
  id: string; block: string; block_title: string; title: string; does: string;
  inputs: string[]; outputs: string[]; cost: string; human: string[]; per_clip: boolean; home: string;
  status: StepStatus;
}
export interface RunDetail { run_id: string; mode: string; clips: string[]; steps: Step[] }
export interface FileInfo { path: string; kind: "image" | "video" | "json" | "yaml" | "text" | "other"; size: number }

async function getJson<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return r.json() as Promise<T>;
}

const enc = encodeURIComponent;

export const getRuns = () => getJson<RunSummary[]>("/api/runs");
export const getRun = (runId: string) => getJson<RunDetail>(`/api/runs/${enc(runId)}`);
export const getFiles = (runId: string, stepId: string, clip?: string) =>
  getJson<FileInfo[]>(`/api/runs/${enc(runId)}/steps/${enc(stepId)}/files${clip ? `?clip=${enc(clip)}` : ""}`);
export const fileUrl = (runId: string, path: string) =>
  `/api/runs/${enc(runId)}/file/${path.split("/").map(enc).join("/")}`;
/** mp4 transcoded to H.264 by the server when needed (browsers cannot play the pipeline's mpeg4). */
export const videoUrl = (runId: string, path: string) =>
  `/api/runs/${enc(runId)}/video/${path.split("/").map(enc).join("/")}`;
export const frameUrl = (runId: string, clip: string, camera: string, t: number, w: number) =>
  `/api/runs/${enc(runId)}/clips/${enc(clip)}/frame?camera=${enc(camera)}&t=${t}&w=${w}`;

/** "20260303_0900_VF6_01_..." -> "03/03" */
export function clipLabel(clip: string): string {
  const m = /^(\d{4})(\d{2})(\d{2})/.exec(clip);
  return m ? `${m[3]}/${m[2]}` : clip;
}

export function statusText(s: StepStatus): string {
  if (s.how === "run") return `chạy ${s.date ?? ""}`.trim();
  if (s.how === "reuse") return `dùng lại ${s.date ?? ""}${s.source ? `, từ ${s.source}` : ""}`.replace(" ,", ",").trim();
  if (s.how === "skipped") return "bỏ qua";
  return "chưa có";
}

export interface Segment { start_s: number; end_s: number; label: string }
export interface KeyframeSource { kind: string; tag?: string; start_s?: number; end_s?: number; track_id?: number; side?: string; cls?: string }
export interface Keyframe { t_s: number; status: string; sources: KeyframeSource[]; clamped_from_s?: number | null }
export interface Timeline {
  duration_s: number;
  cameras: string[];
  ego: { t_s: number[]; speed_mps: number[]; yaw_deg: number[] };
  lanes: {
    meta_long: Segment[]; meta_lat: Segment[]; cut_in: Segment[]; human_cut_in: Segment[];
    keyframes: Keyframe[]; keyframe_candidates: Keyframe[];
  };
}

export const getTimeline = (runId: string, clip: string) =>
  getJson<Timeline>(`/api/runs/${enc(runId)}/clips/${enc(clip)}/timeline`);
export const getFileJson = <T,>(runId: string, path: string) => getJson<T>(fileUrl(runId, path));

export interface SampleItem { id: string; clip_id: string; t0_s: number; cot?: string | null; cot_source?: string | null }
export interface SkippedSample { clip_id: string; t0_us: number; t0_s: number; reason: string; vlm_cot?: string }
export interface SampleList {
  count: number;
  checks_summary: Record<string, unknown>;
  items: SampleItem[];
  skipped?: SkippedSample[];
}
export interface SampleDetail {
  id: string; clip_id: string; t0_s: number; cameras: string[];
  frames: Record<string, { idx: number; t_s: number }[]>;
  history_xyz: number[][]; future_xyz: number[][]; decoded_future_xyz: number[][] | null; decoded_error: string | null;
  history_tokens: number[]; future_tokens: number[];
  cot?: string | null;
  checks: Record<string, number>;
}

export const getSamples = (runId: string, phase: 1 | 2) =>
  getJson<SampleList>(`/api/runs/${enc(runId)}/samples?phase=${phase}`);
export const getSample = (runId: string, phase: 1 | 2, id: string) =>
  getJson<SampleDetail>(`/api/runs/${enc(runId)}/samples/${phase}/${id.split("/").map(enc).join("/")}`);
export const frameByIdxUrl = (runId: string, clip: string, camera: string, idx: number, w: number) =>
  `/api/runs/${enc(runId)}/clips/${enc(clip)}/frame_by_idx?camera=${enc(camera)}&idx=${idx}&w=${w}`;
