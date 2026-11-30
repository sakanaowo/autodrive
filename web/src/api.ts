// Typed calls to the tagdrive.server API (same origin; Vite proxies /api in dev).

export type Page<T> = { items: T[]; total: number; limit: number; offset: number };

export type Clip = {
  id: string;
  vehicle: string | null;
  duration_s: number;
  cameras: string[];
  frames: Record<string, number>;
};

export type Run = {
  name: string;
  model: string | null;
  reasoning_effort: string | null;
  updated: string | null;
  clips: string[];
  cost_usd: number;
  calls: number;
  errors: number;
};

/** An input / output of a step; `ref` names the quick view drawn when it is clicked. */
export type Io = { text: string; ref: string | null };
/** A parameter of a step's method, with the value the clip / run actually used. */
export type Param = { name: string; source: string; desc: string; value: string | null; from: string };
/** Detailed method behind "Làm gì". */
export type How = { steps: string[]; params: Param[]; code: string[] };

export type Step = {
  no: string;
  name: string;
  does: string;
  inputs: Io[];
  outputs: Io[];
  feeds: string[];
  view: string | null;
  todo: boolean;
  added: boolean;
  how: How | null;
  why: string | null; // purpose of the step, one line
};

export type NodeKind = "data" | "process" | "todo";

export type GraphNode = {
  id: string;
  kind: NodeKind;
  label: string;
  what: string;
  pos: [number, number];
  note: string | null;
  view: string | null;
  steps: Step[];
  ext_in: string | null;
  ext_out: string | null;
  group: string | null; // canvas group (Graph.groups)
  inputs: string[];
  outputs: string[];
};

export type GraphEdge = { source: string; target: string; todo: boolean };

export type StepStat = { text: string; bad: boolean; warn?: boolean };

export type NodeStat = {
  status: "done" | "missing" | "error" | "todo";
  lines: string[];
  steps: Record<string, StepStat>;
  badge: string | null;
  badge_kind: "warn" | "info";
  callout: string | null;
  callout_step: string | null; // shown only on this step
};

export type GraphGroup = { id: string; label: string };
export type Graph = { nodes: GraphNode[]; edges: GraphEdge[]; groups?: GraphGroup[]; stats?: Record<string, NodeStat> };

export type Keyframe = {
  t_us: number;
  sources: { kind: string; tag?: string; start_s?: number; end_s?: number; track_id?: number }[];
  clamped_from_us: number | null;
  status: string;
  has_label: boolean;
  verdict?: Verdict | null; // keyframe list of a run only
};

export type Verdict = "ok" | "wrong" | "unsure";
export type Usage = {
  prompt_tokens: number;
  response_tokens: number;
  reasoning_tokens: number;
  cached_input_tokens: number;
  cost_usd: number | null;
};
/** One validation pass of a label; evaluation holds 0-1 scores and `explanation`. */
export type StageResult = {
  ok: boolean | null;
  error: string | null;
  parse_error: string | null;
  evaluation: Record<string, number | string> | null;
  frame_times_us: number[] | null;
  usage: Usage | null;
  video_segment: string | null;
} | null;
export type ReviewEntry = { clip_id: string; t_s: number; coc: string; verdict: Verdict | null; note: string; corrected_coc: string };
export type LabelFrame = { file: string; t_us: number; frame_idx: number };
/** Structured CoC sample of the paper (§4.1): driving decision (Tab. 1) + critical components (Tab. 2).
 * Only labels of prompt coc_structured_v1 have it; sentence-only labels give null. */
export type CocStructured = {
  driving_decision: { longitudinal: string; lateral: string; lateral_direction: "left" | "right" | "none" };
  critical_components: { category: string; description: string; uncertainty: "low" | "high" | "none" }[];
};

export type KeyframeDetail = {
  clip_id: string;
  t_us: number;
  keyframe: Keyframe;
  label: {
    coc: string;
    structured: CocStructured | null;
    prompt_version: string | null;
    frames: LabelFrame[];
    prompt: { role: string; m_type: string; content: string | null }[];
    usage: Usage | null;
    extra: Record<string, unknown>;
  } | null;
  validation: Record<string, StageResult>;
  review: ReviewEntry | null;
};
export type ReviewBody = { verdict: Verdict | null; note: string; corrected_coc: string };

/** Every candidate t0 of a clip: "ok" or why it gives no driving sample. */
export type T0s = {
  step_us: number;
  t0_us: number[];
  status: string[];
  camera: (string | null)[];
  counts: Record<string, number>;
  ego_span_s: [number, number]; // egomotion (from NAV): usually wider than the camera span
  camera_span_s: [number, number]; // every camera has frames
};
export type SampleKey = { name: string; shape: (number | null)[]; value: string | number | null; desc: string };
export type SampleB =
  | { valid: false; t0_us: number; reason: string; kind: string | null; camera: string | null }
  | {
      valid: true;
      t0_us: number;
      camera_names: string[];
      image_frame_idx: number[][];
      image_files: string[][];
      history_xyz: number[][];
      future_xyz: number[][];
      history_t: number[];
      future_t: number[];
      history_yaw_deg: number[];
      future_yaw_deg: number[];
      times_us: { history: number[]; future: number[]; images: number[] };
      ego_t_us: number[];
      absolute_timestamps: number[][];
      relative_timestamps: number[][];
      camera_tmin: number;
      ego_t0_relative: number;
      keys: SampleKey[];
    };

export type Timeline = {
  clip_id: string;
  duration_s: number;
  camera: string;
  frame_t: number[];
  speed: { t: number[]; v: number[] };
  ego: { t: number[]; x: number[]; y: number[]; heading_deg: number[] };
  meta_action: { tag: string; start_s: number; end_s: number }[];
  cut_in: { start_s: number; end_s: number; track_id: number | null; side: string | null; enter_s: number | null; confidence: number; source: string }[];
  quality: { kind: string; camera: string | null; start_s: number; end_s: number }[];
  window: [number, number];
  keyframes: Keyframe[];
  keyframes_source: "run" | "computed";
};

export type Track = {
  id: number;
  cls: string;
  t: number[];
  frame: number[];
  box: [number, number, number, number][];
  x_fwd: (number | null)[];
  y_lat: (number | null)[];
};
export type Tracks = {
  available: boolean;
  tracks: Track[];
  lane: { t: number[]; left_m: (number | null)[]; right_m: (number | null)[] } | null;
};

export type Sensor = {
  name: string;
  kind: "camera" | "lidar" | "csv";
  n: number;
  start_s: number;
  end_s: number;
  rate_hz: number | null;
  jitter_ms: number | null;
  gaps: number | null;
};
export type Sensors = { camera_span: [number, number]; sensors: Sensor[] };
export type NavPath = { available: boolean; t: number[]; east: number[]; north: number[]; speed: number[] };
export type Lidar = {
  available: boolean;
  t: number;
  file: string;
  n_sweeps: number;
  radius_m: number;
  points: [number, number, number][];
};
export type Cameras = { frame_t: Record<string, number[]> };
export type FieldRow = { name: string; value: string | number | boolean | null; unit: string; desc: string };
export type FieldSection = { title: string; file: string; note?: string; rows: FieldRow[] };
export type Fields = { t: number; sections: Record<string, FieldSection> };

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

type Params = Record<string, string | number | undefined | null>;

function url(path: string, params?: Params): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params ?? {})) if (v !== undefined && v !== null) q.set(k, String(v));
  const s = q.toString();
  return `/api/${path}${s ? `?${s}` : ""}`;
}

async function request<T>(method: string, path: string, params?: Params, body?: unknown): Promise<T> {
  const res = await fetch(url(path, params), {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json() as Promise<T>;
}

/** One CoC label of a run with its 3 passes, the verdict and whether the C sample on disk carries it. */
export type LabelStage = { ok: boolean; min: number | null; hallucination: number | null; explanation: string | null };
export type LabelItem = {
  clip_id: string;
  t_us: number;
  sources: Keyframe["sources"];
  coc: string;
  structured: CocStructured | null;
  cost_usd: number | null;
  stages: Record<"1" | "2" | "3", LabelStage | null>;
  verdict: Verdict | null;
  note: string;
  corrected_coc: string;
  sample: { human_review: ReviewEntry | null; stale: boolean } | null;
};
export type Labels = { run: string; reviewer: string | null; review_error: string | null; items: LabelItem[]; needs_rebuild: number };
/** One C sample as written to disk (samples/<t>.npz + .json). */
export type SampleC = {
  clip_id: string;
  t_us: number;
  files: { npz: string; json: string; npz_bytes: number; json_bytes: number };
  meta: {
    cot: string;
    t0_us: number;
    camera_names: string[];
    keyframe: { sources: Keyframe["sources"] | null; clamped_from_us: number | null };
    validation: Record<string, Record<string, number | string> | null>;
    label: { model: string | null; reasoning_effort: string | null; coc_prompt_version: string | null; feed_lateral_meta_action: boolean | null };
    action_space: { name: string; dt: number; n_waypoints: number; columns: string[]; normalized: boolean };
    human_review: ReviewEntry | null;
    [k: string]: unknown;
  };
  n_image_files: number;
  arrays: { name: string; shape: number[]; dtype: string }[];
  future_t: number[];
  history_xyz: number[][];
  future_xyz: number[][];
  action: { accel_mps2: number[]; curvature_1pm: number[] } | null;
  stale: boolean;
};
/** Results page of a run (GET /runs/{run}/summary). */
export type Summary = {
  run: Run;
  window_s: [number, number];
  cost: { clip_id: string; coc: number; stage1: number; stage2: number; stage3: number; calls: number; errors: number }[];
  verdicts: Record<Verdict | "none", number>;
  labels: Labels;
  disagree: {
    kind: "vlm_only" | "tagger_only";
    clip_id: string;
    t_us: number;
    coc: string | null;
    verdict: Verdict | null;
    note: string;
    tag: { start_s: number; end_s: number; track_id: number | null; enter_s: number | null } | null;
    frame_idx: number;
  }[];
};
export type Job = {
  id: string;
  kind: string;
  state: "queued" | "running" | "done" | "error";
  progress: [number, number] | null;
  result: unknown;
  error: string | null;
};

export const api = {
  clips: (limit = 200, offset = 0) => request<Page<Clip>>("GET", "clips", { limit, offset }),
  runs: (limit = 200, offset = 0) => request<Page<Run>>("GET", "runs", { limit, offset }),
  graph: (clip?: string, run?: string) => request<Graph>("GET", "graph", { clip, run }),
  note: (path: string) => request<{ path: string; text: string }>("GET", "notes", { path }),
  timeline: (clip: string, run?: string) => request<Timeline>("GET", `clips/${enc(clip)}/timeline`, { run }),
  tracks: (clip: string) => request<Tracks>("GET", `clips/${enc(clip)}/tracks`),
  sensors: (clip: string) => request<Sensors>("GET", `clips/${enc(clip)}/raw/sensors`),
  nav: (clip: string) => request<NavPath>("GET", `clips/${enc(clip)}/raw/nav`),
  lidar: (clip: string, t: number) => request<Lidar>("GET", `clips/${enc(clip)}/raw/lidar`, { t: t.toFixed(3) }),
  cameras: (clip: string) => request<Cameras>("GET", `clips/${enc(clip)}/cameras`),
  fields: (clip: string, t: number) => request<Fields>("GET", `clips/${enc(clip)}/fields`, { t: t.toFixed(3) }),
  t0s: (clip: string) => request<T0s>("GET", `clips/${enc(clip)}/t0s`),
  sampleB: (clip: string, t0_us: number) => request<SampleB>("GET", `clips/${enc(clip)}/sample_b`, { t0_us }),
  keyframes: (run: string, clip: string) => request<Page<Keyframe>>("GET", `runs/${enc(run)}/${enc(clip)}/keyframes`),
  keyframe: (run: string, clip: string, t_us: number) =>
    request<KeyframeDetail>("GET", `runs/${enc(run)}/${enc(clip)}/keyframes/${t_us}`),
  saveReview: (run: string, clip: string, t_us: number, body: ReviewBody) =>
    request<ReviewEntry>("PUT", `runs/${enc(run)}/review/${enc(clip)}/${t_us}`, undefined, body),
  labels: (run: string, clip?: string) => request<Labels>("GET", `runs/${enc(run)}/labels`, { clip }),
  sampleC: (run: string, clip: string, t_us: number) => request<SampleC>("GET", `runs/${enc(run)}/${enc(clip)}/samples/${t_us}`),
  summary: (run: string) => request<Summary>("GET", `runs/${enc(run)}/summary`),
  rebuild: (run: string) => request<{ job_id: string }>("POST", `runs/${enc(run)}/rebuild`),
  job: (id: string) => request<Job>("GET", `jobs/${enc(id)}`),
};

const enc = encodeURIComponent;

export const vaultFileUrl = (name: string) => url("vault-file", { name });
export const frameUrl = (clip: string, camera: string, idx: number, w?: number) =>
  url(`clips/${encodeURIComponent(clip)}/frames/${camera}/${idx}`, { w });
