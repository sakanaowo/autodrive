export interface RunSummary { run_id: string; mode: string; clips: string[]; created: string | null }
export interface StepStatus { how: string | null; date: string | null; source: string | null; note: string | null }
export interface Step {
  id: string; block: string; block_title: string; title: string; does: string;
  inputs: string[]; outputs: string[]; cost: string; human: string[]; per_clip: boolean; home: string;
  status: StepStatus;
}
export interface RunDetail { run_id: string; mode: string; clips: string[]; steps: Step[]; has_api_key: boolean }
export interface FileInfo { path: string; kind: "image" | "video" | "json" | "yaml" | "text" | "other"; size: number }

export type PipelineLaneId = "phase0" | "preprocess" | "phase1" | "phase2";
export interface PipelineNode {
  id: string;
  lane: PipelineLaneId;
  kind: "source" | "step" | "export";
  cost: "" | "api" | "human";
  per_clip: boolean;
  modes: string[];
  metrics: string[];
  checks: CheckDefinition[];
}
export interface PipelineGraph {
  lanes: { id: PipelineLaneId }[];
  nodes: PipelineNode[];
  edges: { source: string; target: string }[];
  sinks: { lane: PipelineLaneId }[];
}

export type NodeStatus = "run" | "reuse" | "running" | "failed" | "not_run" | "waiting_human" | "n_a";
export type ReportUnit = "" | "s" | "m" | "usd" | "count" | "ratio" | "mb";
export interface ReportMetric { key: string; value: number | string; unit: ReportUnit }
export interface CheckDefinition {
  key: string;
  unit: ReportUnit;
  op: string;
  threshold: number;
  params: Record<string, unknown>;
}
export interface ReportCheck extends CheckDefinition {
  passed: boolean;
  value: number;
}
export interface SampleError {
  id: string | null;
  clip_id: string | null;
  t0_us: number | null;
  reason: "missing_image" | "past_tokens" | "future_tokens" | "loss_tokens" | "camera_count";
}
export interface NodeReport {
  blocked_reason?: string;
  blocked_count?: number;
  sample_errors?: SampleError[];
  example_summary?: string | null;
  original_call_date?: string;
  status: NodeStatus;
  failed_checks: number;
  available: boolean;
  has_output?: boolean;
  metrics: ReportMetric[];
  checks: ReportCheck[];
  error?: string;
}
export interface RunReport {
  run_id: string;
  mode: string;
  clips: string[];
  nodes: Record<string, NodeReport>;
}

export function requestErrorCode(error: Error & { status?: number }): string {
  return error.status === undefined ? error.name : `HTTP ${error.status}`;
}

async function getJson<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) {
    let msg = `${r.status} ${url}`;
    let detail: unknown;
    try {
      const d = (await r.json()).detail;
      detail = d;
      if (typeof d === "string") msg = d;
      else if (d && typeof d === "object" && !Array.isArray(d) && typeof d.message === "string") msg = d.message;
      else if (d !== undefined) msg = JSON.stringify(d);
    } catch { /* not JSON: keep the status and url */ }
    throw Object.assign(new Error(msg), { status: r.status, detail });
  }
  return r.json() as Promise<T>;
}

const enc = encodeURIComponent;

export const getPipeline = () => getJson<PipelineGraph>("/api/pipeline");
export const getRuns = () => getJson<RunSummary[]>("/api/runs");
export const getRunReport = (runId: string) => getJson<RunReport>(`/api/runs/${enc(runId)}/report`);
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

export interface Segment { start_s: number; end_s: number; label: string }
export interface KeyframeSource { kind: string; tag?: string; start_s?: number; end_s?: number; track_id?: number; side?: string; cls?: string }
export interface Keyframe { t_s: number; status: string; sources: KeyframeSource[]; clamped_from_s?: number | null }
export interface Timeline {
  duration_s: number;
  cameras: string[];
  ego: { t_s: number[]; speed_mps: number[]; yaw_deg: number[] };
  /** set when human_labels/<clip>.yaml cannot be read (the human lane is then empty) */
  human_error?: string | null;
  human_error_code?: string | null;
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

export interface CocScores { [score: string]: number | boolean }
export interface CocReview { verdict: "ok" | "wrong" | "unsure" | null; note: string; corrected_coc: string; reviewer: string | null }
export interface CocItem {
  clip_id: string; t_us: number; t_s: number; sentence: string;
  structured?: {
    driving_decision: { longitudinal: string; lateral: string; lateral_direction: string };
    critical_components: { category: string; description: string; uncertainty: string }[];
  };
  frames: { idx: number; t_s: number }[];
  meta_action_text: string;
  scores: Record<"stage1" | "stage2" | "stage3", CocScores>;
  explanations: Record<"stage1" | "stage2" | "stage3", string | null>;
  review: CocReview;
}

export const getCoc = (runId: string) => getJson<CocItem[]>(`/api/runs/${enc(runId)}/coc`);

/** Save an entry only if its editable fields still match the form's starting values. */
export async function putReview(runId: string, item: CocItem, review: CocReview, baseReview: CocReview) {
  try {
    const saved = await send<{ review: CocReview }>("PUT", `/api/runs/${enc(runId)}/review`, {
      clip_id: item.clip_id, t_us: item.t_us, ...review, base_review: baseReview,
    });
    return { kind: "saved" as const, review: saved.review };
  } catch (error) {
    const { status, detail } = error as { status?: number; detail?: { code?: string; review?: CocReview } };
    if (status === 409 && detail?.code === "review_changed" && detail.review) {
      return { kind: "updated" as const, review: detail.review };
    }
    throw error;
  }
}

// ---- jobs, runs, clips ---------------------------------------------------------------------------------------
export interface Job {
  job_id: string; run_id: string; steps: string[]; status: "running" | "done" | "failed";
  returncode: number | null; started: string; ended: string | null;
}
export type CurrentJob = Pick<Job, "job_id" | "steps" | "status"> & { run_id: string | null };
export interface JobLog { lines: string[]; next: number; status: Job["status"]; returncode: number | null; run_id: string }
export interface EstimateRow { clip_id: string; t_us: number; images: number; input_tokens: number; output_tokens: number; cost_usd: number | null }
export interface Estimate { run_id: string; keyframes_hash: string; rows: EstimateRow[]; total_usd: number | null }

async function send<T>(method: string, url: string, body?: unknown, headers?: Record<string, string>): Promise<T> {
  const res = await fetch(url, { method, headers: { "Content-Type": "application/json", ...headers }, body: body === undefined ? undefined : JSON.stringify(body) });
  if (!res.ok) {
    let msg = `${res.status}`;
    let missing: string[] = [];
    let detail: unknown;
    try {
      const j = await res.json();
      const d = j.detail;
      detail = d;
      if (typeof d === "string") msg = d;
      else if (d && typeof d === "object" && !Array.isArray(d)) { msg = d.message ?? msg; missing = d.missing ?? []; }
      else msg = JSON.stringify(d);
    } catch { /* keep the status */ }
    throw Object.assign(new Error(msg), { status: res.status, missing, detail });
  }
  return res.json() as Promise<T>;
}

export const getCurrentJob = () => getJson<CurrentJob | null>("/api/jobs/current");
export const getRunJobs = (runId: string, step: string) =>
  getJson<Job[]>(`/api/runs/${enc(runId)}/jobs?step=${enc(step)}`);
export const getJobLog = (jobId: string, since: number) => getJson<JobLog>(`/api/jobs/${enc(jobId)}/log?since=${since}`);
export const startJob = (runId: string, steps: string[], overwrite: boolean, language: string) =>
  send<Job>("POST", `/api/runs/${enc(runId)}/jobs`, { steps, overwrite }, { "Accept-Language": language });
export const getEstimate = (runId: string) => send<Estimate>("POST", `/api/runs/${enc(runId)}/estimate`);
export const startApiJob = (runId: string, steps: string[], confirmTotalUsd: number, overwrite: boolean) =>
  send<Job>("POST", `/api/runs/${enc(runId)}/jobs/api`, { steps, confirm_total_usd: confirmTotalUsd, overwrite });
export const createRun = (clips: string[]) => send<{ run_id: string }>("POST", "/api/runs", { clips });
export interface RawClip {
  clip_id: string;
  missing?: string[];
  date?: string | null;
  vehicle?: string | null;
  duration_s?: number | null;
  camera_count?: number;
  expected_camera_count?: number;
}
export const getRawClips = (clips?: string[], check = clips !== undefined) => {
  const params = new URLSearchParams();
  if (check) params.set("check", "true");
  clips?.forEach((clip) => params.append("clip", clip));
  return getJson<RawClip[]>(`/api/clips${params.size ? `?${params}` : ""}`);
};
export const addClip = (path: string) => send<{ clip_id: string }>("POST", "/api/clips", { path });

export type FolderPurpose = "clip" | "export";
export const pickFolder = (body: { purpose: FolderPurpose; lang: string; start?: string; run?: string }) =>
  send<{ path: string | null }>("POST", "/api/fs/pick", body);
export interface FolderEntry { name: string; path: string; kind: "clip_ok" | "clip_bad" | "dir" }
export interface FolderListing {
  path: string;
  parent: string | null;
  crumbs: Omit<FolderEntry, "kind">[];
  entries: FolderEntry[];
}
export type FolderLocation = { path: string } | { root: "home" | "data" };
export const getFolders = (purpose: FolderPurpose, location?: FolderLocation, run?: string) =>
  getJson<FolderListing>(`/api/fs/dirs?${new URLSearchParams({ purpose, ...location, ...(run ? { run } : {}) })}`);
export const inspectClip = (path: string) => getJson<RawClip>(`/api/clips/inspect?path=${enc(path)}`);
export const createFolder = (parent: string, name: string) =>
  send<{ path: string }>("POST", "/api/fs/mkdir", { parent, name });

export interface ExportEntry {
  name: string;
  created: string;
  samples: number;
  size_mb?: number;
  missing: boolean;
  path: string;
}
export type ExportSelection = { phase: 1 | 2; out_parent?: string };
export interface ExportPreview { samples: number; clips: number; est_size_mb: number; out_parent: string }
export interface ExportResult { out_dir: string; count: number }

const exportsUrl = (runId: string) => `/api/runs/${enc(runId)}/exports`;
export const getExports = (runId: string, phase: 1 | 2) =>
  getJson<ExportEntry[]>(`${exportsUrl(runId)}?phase=${phase}`);
export const previewExport = (runId: string, { phase, out_parent }: ExportSelection) => {
  const query = new URLSearchParams({ phase: String(phase), ...(out_parent ? { out_parent } : {}) });
  return getJson<ExportPreview>(`${exportsUrl(runId)}/preview?${query}`);
};
export const exportSamples = (runId: string, body: ExportSelection, language: "vi" | "en") =>
  send<ExportResult>("POST", `/api/runs/${enc(runId)}/export`, body, { "Accept-Language": language });

// ---- human cut-in labels (T3e) -------------------------------------------------------------------------------
export interface CutInLabel {
  start_s: number; enter_s?: number | null; end_s: number; cls?: string; side?: string; start_observed?: boolean; note?: string;
  /** keys the form does not edit: sent back unchanged so a save keeps them */
  [extra: string]: unknown;
}
export interface CutInLabels { labeled: boolean; labels: CutInLabel[]; has_body_comments: boolean }

const labelsUrl = (runId: string, clip: string) => `/api/runs/${enc(runId)}/clips/${enc(clip)}/cut_in_labels`;
export const getCutInLabels = (runId: string, clip: string) => getJson<CutInLabels>(labelsUrl(runId, clip));
/** Replace the clip's whole label list; rejects with the server's message (422, or 409 while a job runs). */
export const putCutInLabels = (runId: string, clip: string, labels: CutInLabel[]) =>
  send<CutInLabels>("PUT", labelsUrl(runId, clip), { labels });
