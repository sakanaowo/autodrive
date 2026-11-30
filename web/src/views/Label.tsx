// A -> C steps 3-6 on one keyframe: which keyframe, the 16 frames the VLM saw, the prompt, the CoC sentence,
// the 3 validation passes and the human review form.
import { useEffect, useRef, useState } from "react";
import { api, frameUrl, type CocStructured, type Keyframe, type KeyframeDetail, type LabelFrame, type ReviewEntry, type StageResult, type Timeline as TL, type Verdict } from "../api";
import { metaName } from "../util";

export const kfSources = (k: Pick<Keyframe, "sources">) => k.sources.map((s) => (s.kind === "cut_in" ? `cut-in xe ${s.track_id ?? ""}` : metaName(s.tag ?? ""))).join(", ");

export const VERDICT_VI: Record<Verdict, string> = { ok: "Đúng", wrong: "Sai", unsure: "Chưa chắc" };

// paper Tab. 1 decisions and Tab. 2 categories (names as the VLM returns them) with a short Vietnamese meaning
const DECISION_VI: Record<string, string> = {
  "Set speed tracking": "giữ / đạt tốc độ khi đường thoáng",
  "Lead obstacle following": "giữ khoảng cách với xe trước cùng làn",
  "Speed adaptation (road events)": "chỉnh tốc độ theo đường: cua, dốc, gờ, vòng xuyến",
  "Gap-searching (for LC/merge/zipper)": "chỉnh tốc độ tìm khe để chuyển / nhập làn",
  "Acceleration for passing/overtaking": "tăng tốc để vượt",
  "Yield (agent right-of-way)": "chậm / dừng nhường đường (cả xe cắt mặt)",
  "Stop for static constraints": "dừng ở vạch, đèn đỏ",
  "Lane keeping & centering": "giữ làn",
  "Merge / Split (facility change)": "nhập / tách đường (ramp)",
  "Out-of-lane nudge (straddle avoidance)": "lấn vạch ngắn để tránh rồi về làn",
  "In-lane nudge": "lệch trong làn để tránh",
  "Lane change (lateral push)": "chuyển sang làn bên",
  "Pull-over / curb approach": "tấp lề",
  "Turn (intersection/roundabout/U-turn)": "rẽ, vòng xuyến, quay đầu",
  "Lateral maneuver abort": "huỷ thao tác ngang đang làm",
  None: "không có quyết định ở kênh này",
};
const CATEGORY_VI: Record<string, string> = {
  "Critical objects": "vật thể",
  "Traffic lights": "đèn giao thông",
  "Yield/Stop control": "biển nhường / dừng",
  "Road events": "đặc điểm đường",
  "Lane / lanelines": "làn, vạch kẻ",
  "Routing intent": "hướng cần đi",
  "ODD constraints": "điều kiện vận hành",
};
const DIR_VI = { left: "trái", right: "phải" } as const;
const UNCERTAINTY_VI = { low: "đoán, khá chắc", high: "đoán, chưa chắc" } as const;

function Decision({ name, dir = "none" }: { name: string; dir?: CocStructured["driving_decision"]["lateral_direction"] }) {
  return (
    <span className={`dec${name === "None" ? " none" : ""}`}>
      <b>
        {name}
        {dir !== "none" && `, ${DIR_VI[dir]}`}
      </b>
      {DECISION_VI[name] && <span className="gloss">{DECISION_VI[name]}</span>}
    </span>
  );
}

/** The structured part of a CoC label (paper §4.1): one longitudinal and one lateral decision, then the critical
 * components the sentence is allowed to name. Sentence-only labels (repo prompt) say so instead. */
export function StructuredView({ s }: { s: CocStructured | null }) {
  if (!s) return <p className="muted small">Nhãn này chỉ có câu (prompt của repo): chưa tách quyết định lái và critical components.</p>;
  const d = s.driving_decision;
  return (
    <dl className="facts struct">
      <div>
        <dt>quyết định dọc</dt>
        <dd>
          <Decision name={d.longitudinal} />
        </dd>
      </div>
      <div>
        <dt>quyết định ngang</dt>
        <dd>
          <Decision name={d.lateral} dir={d.lateral_direction} />
        </dd>
      </div>
      <div>
        <dt>critical components</dt>
        <dd>
          {s.critical_components.length ? (
            <ul className="comps">
              {s.critical_components.map((c, i) => (
                <li key={i}>
                  <span className="cat" title={c.category}>
                    {CATEGORY_VI[c.category] ?? c.category}
                  </span>
                  {c.description}
                  {c.uncertainty !== "none" && <span className="unc">{UNCERTAINTY_VI[c.uncertainty]}</span>}
                </li>
              ))}
            </ul>
          ) : (
            <span className="muted">không có (quyết định không do yếu tố nào gây ra)</span>
          )}
        </dd>
      </div>
    </dl>
  );
}
const VERDICT_KEYS: Verdict[] = ["ok", "wrong", "unsure"];

/** The labeled keyframes of the run as chips: time, where it comes from, review state. */
export function KfPicker({ items, kf, onPick }: { items: Keyframe[]; kf: number | null; onPick: (t_us: number) => void }) {
  const labeled = items.filter((k) => k.has_label);
  if (!labeled.length) return <p className="muted">Lần chạy này chưa có nhãn nào cho clip.</p>;
  const done = labeled.filter((k) => k.verdict).length;
  return (
    <div className="kfpick" role="tablist" aria-label="Keyframe có nhãn">
      <span className="kfpick-lab">
        Keyframe ({done}/{labeled.length} đã duyệt)
      </span>
      {labeled.map((k) => (
        <button key={k.t_us} role="tab" aria-selected={k.t_us === kf} className={`kfchip ${k.verdict ?? "none"}`} onClick={() => onPick(k.t_us)}>
          <b>{(k.t_us / 1e6).toFixed(2)} s</b>
          <span>{kfSources(k)}</span>
          <i>{k.verdict ? VERDICT_VI[k.verdict] : "chưa duyệt"}</i>
        </button>
      ))}
    </div>
  );
}

const rel = (f: LabelFrame, kf: number) => (f.t_us - kf) / 1e6;
const fmtRel = (r: number) => `${r > 0 ? "+" : r < 0 ? "−" : ""}${Math.abs(r).toFixed(1)} s`;

type Said = { lon: string | null; lat: string | null; v: number | null };
type Prompt = NonNullable<KeyframeDetail["label"]>["prompt"];

const NA = "Not Available";
const viAction = (en: string) => (en.trim() === NA ? null : metaName(en.trim().toLowerCase().replace(/ /g, "_")));

/** What the prompt text says for each sampled time (key: offset in s, 1 decimal): the meta-action lines
 * "(t=-2.0s) longitudinal: X, lateral: Y, lane: Z" and the longitudinal speed series. */
export function promptPerFrame(prompt: Prompt): Map<string, Said> {
  const out = new Map<string, Said>();
  const key = (r: string) => parseFloat(r).toFixed(1).replace("-0.0", "0.0");
  const get = (k: string) => out.get(k) ?? out.set(k, { lon: null, lat: null, v: null }).get(k)!;
  for (const m of prompt) {
    const text = m.content ?? "";
    for (const x of text.matchAll(/\(t=([+-]?\d+\.\d)s\) longitudinal: ([^,]+), lateral: ([^,]+), lane:/g)) {
      const e = get(key(x[1]));
      e.lon = viAction(x[2]);
      e.lat = viAction(x[3]);
    }
    for (const x of text.matchAll(/\(t=([+-]?\d+\.\d)s, v_long=([+-]?\d+\.\d+) m\/s\)/g)) get(key(x[1])).v = parseFloat(x[2]);
  }
  return out;
}

function speedAt(tl: TL, s: number): number | null {
  const ts = tl.speed.t;
  if (!ts.length || s < ts[0] || s > ts[ts.length - 1]) return null;
  let i = ts.findIndex((x) => x >= s);
  if (i <= 0) return tl.speed.v[0];
  const a = ts[i - 1], b = ts[i];
  return tl.speed.v[i - 1] + ((s - a) / (b - a)) * (tl.speed.v[i] - tl.speed.v[i - 1]);
}

function metaAt(tl: TL, ch: "long" | "lat", s: number): string | null {
  const m = tl.meta_action.find((x) => x.tag.startsWith(`ego.${ch}.`) && x.start_s <= s && s < x.end_s);
  return m ? metaName(m.tag) : null;
}

type StripProps = {
  clip: string;
  frames: LabelFrame[];
  kf: number;
  t: number;
  tl: TL;
  onSeek: (t: number) => void;
  lateral?: boolean;
  only?: number[] | null; // frame times of one validation pass; the others are dimmed
  compact?: boolean;
  prompt?: Prompt; // captions are read from the prompt text when given
};

/** The 16 frames of the 8 s window, with what the prompt says about each (meta-action, speed). */
export function Window16({ clip, frames, kf, t, tl, onSeek, lateral = false, only = null, compact = false, prompt }: StripProps) {
  const cur = [...frames].reverse().find((f) => f.t_us / 1e6 <= t + 1e-3)?.t_us;
  const said = prompt ? promptPerFrame(prompt) : null;
  return (
    <ol className={`w16${compact ? " compact" : ""}`}>
      {frames.map((f) => {
        const r = rel(f, kf);
        const s = f.t_us / 1e6;
        // the sampled time is on the 0.5 s grid; the frame is the latest one at or before it
        const sample = Math.round(r * 2) / 2;
        const p = said?.get(sample.toFixed(1).replace("-0.0", "0.0"));
        const v = p ? p.v : speedAt(tl, kf / 1e6 + sample);
        const lon = p ? p.lon : metaAt(tl, "long", kf / 1e6 + sample + 1e-6);
        const lat = p ? p.lat : lateral ? metaAt(tl, "lat", kf / 1e6 + sample + 1e-6) : null;
        const cls = [Math.abs(r) < 0.05 && "kf", f.t_us === cur && "cur", only && !only.includes(f.t_us) && "dim"].filter(Boolean).join(" ");
        return (
          <li key={f.t_us} className={cls || undefined}>
            <button onClick={() => onSeek(s)} title={`${f.file}, frame ${f.frame_idx}, ${s.toFixed(2)} s`}>
              <img src={frameUrl(clip, "CAM_P_F", f.frame_idx, 320)} alt={`ảnh ${fmtRel(r)}`} loading="lazy" />
              <span className="w16-t">{Math.abs(r) < 0.05 ? "keyframe" : fmtRel(r)}</span>
              {!compact && (
                <span className="w16-m">
                  {[lon, lat].filter(Boolean).join(", ") || "–"}
                  <br />
                  {v === null ? "" : `${v.toFixed(2)} m/s`}
                </span>
              )}
            </button>
          </li>
        );
      })}
    </ol>
  );
}

/** The 8 messages sent to the VLM, as logged in cot_<t>.yaml (images replaced by file names). */
export function PromptView({ prompt }: { prompt: NonNullable<KeyframeDetail["label"]>["prompt"] }) {
  return (
    <ol className="msgs">
      {prompt.map((m, i) => {
        const video = m.m_type === "video";
        const text = (m.content ?? "").trim();
        const first = text.split("\n").find((l) => l.trim()) ?? "";
        return (
          <li key={i}>
            <details>
              <summary>
                <span className={`role ${m.role}`}>{m.role === "system" ? "hệ thống" : "người dùng"}</span>
                <span className="msg-first">{video ? "16 ảnh CAM_P_F (dải ảnh ở trên)" : first}</span>
                <span className="muted small">{video ? "" : `${text.length} ký tự`}</span>
              </summary>
              {!video && <pre>{text}</pre>}
            </details>
          </li>
        );
      })}
    </ol>
  );
}

const usd = (v: number | null | undefined) => (v === null || v === undefined ? "–" : `$${v.toFixed(4)}`);

/** The CoC sentence of the keyframe, with model, tokens and cost of the call. */
export function CocCard({ detail }: { detail: KeyframeDetail }) {
  const L = detail.label;
  if (!L) return <p className="muted">Keyframe này chưa có nhãn.</p>;
  const u = L.usage;
  const x = L.extra as Record<string, string | number | null>;
  return (
    <div className="coc">
      <blockquote>{L.coc}</blockquote>
      <StructuredView s={L.structured} />
      <dl className="facts">
        <div>
          <dt>keyframe</dt>
          <dd>
            {(detail.t_us / 1e6).toFixed(2)} s, {kfSources(detail.keyframe)}
            {detail.keyframe.clamped_from_us !== null && `, dời từ ${(detail.keyframe.clamped_from_us / 1e6).toFixed(2)} s`}
          </dd>
        </div>
        <div>
          <dt>model</dt>
          <dd>
            {String(x.model ?? "–")}, suy luận {String(x.reasoning_effort ?? "–")}
          </dd>
        </div>
        <div>
          <dt>token vào</dt>
          <dd>{u?.prompt_tokens.toLocaleString("vi-VN") ?? "–"}</dd>
        </div>
        <div>
          <dt>token ra</dt>
          <dd>
            {u?.response_tokens.toLocaleString("vi-VN") ?? "–"} (suy luận {u?.reasoning_tokens ?? "–"})
          </dd>
        </div>
        <div>
          <dt>chi phí</dt>
          <dd>{usd(u?.cost_usd)}</dd>
        </div>
        <div>
          <dt>thời gian chờ</dt>
          <dd>{x.seconds ?? "–"} s</dd>
        </div>
      </dl>
    </div>
  );
}

export const STAGES = [
  { no: "1", name: "Lượt 1: bằng chứng", seg: "4 ảnh, 2 s trước keyframe" },
  { no: "2", name: "Lượt 2: hành vi", seg: "12 ảnh, 6 s sau" },
  { no: "3", name: "Lượt 3: nguyên nhân", seg: "cả 16 ảnh" },
];

const SCORE_VI: Record<string, string> = {
  visual_evidence_score: "cảnh trong câu thấy được trong ảnh",
  scene_factor_hallucination_score: "bịa chi tiết cảnh",
  behavior_match_score: "hành vi khớp",
  longitudinal_match_score: "khớp hành vi dọc",
  lateral_match_score: "khớp hành vi ngang",
  behavior_hallucination_score: "bịa hành vi",
  decision_supported_by_video: "video ủng hộ quyết định",
  causal_evidence_score: "thấy nguyên nhân",
  causal_consistency_score: "nguyên nhân hợp lý",
  causal_hallucination_score: "bịa nguyên nhân",
};

/** Score bars; a hallucination score is good when low. */
export function Scores({ ev }: { ev: Record<string, number | string> }) {
  return (
    <ul className="scores">
      {Object.entries(ev)
        .filter(([k, v]) => k !== "explanation" && typeof v === "number")
        .map(([k, v]) => {
          const bad = k.includes("hallucination");
          const n = v as number;
          const good = bad ? n <= 0.3 : n >= 0.7;
          return (
            <li key={k} title={k}>
              <span className="sc-name">
                {SCORE_VI[k] ?? k.replace(/_/g, " ")}
              </span>
              <span className="sc-bar">
                <span className={good ? "good" : "low"} style={{ width: `${Math.max(2, n * 100)}%` }} />
              </span>
              <b>{n.toFixed(2)}</b>
            </li>
          );
        })}
    </ul>
  );
}

function StageCard({ no, name, seg, r, clip, frames, kf, onSeek }: { no: string; name: string; seg: string; r: StageResult; clip: string; frames: LabelFrame[]; kf: number; onSeek: (t: number) => void }) {
  const times = r?.frame_times_us ?? [];
  const used = frames.filter((f) => times.includes(f.t_us));
  return (
    <section className="stage">
      <header>
        <b>{name}</b>
        <span>{seg}</span>
      </header>
      <div className="stage-imgs">
        {used.map((f) => (
          <button key={f.t_us} onClick={() => onSeek(f.t_us / 1e6)} title={fmtRel(rel(f, kf))}>
            <img src={frameUrl(clip, "CAM_P_F", f.frame_idx, 320)} alt="" loading="lazy" />
          </button>
        ))}
      </div>
      {!r ? (
        <p className="muted small">Lượt {no} chưa chạy.</p>
      ) : !r.ok || !r.evaluation ? (
        <p className="err small">Lỗi: {r.error ?? r.parse_error ?? "không rõ"}</p>
      ) : (
        <>
          <Scores ev={r.evaluation} />
          <p className="expl">{String(r.evaluation.explanation ?? "")}</p>
          <p className="muted small">
            {r.usage ? `${r.usage.prompt_tokens.toLocaleString("vi-VN")} token vào, ${usd(r.usage.cost_usd)}` : ""}
          </p>
        </>
      )}
    </section>
  );
}

export function StagesView({ clip, detail, onSeek }: { clip: string; detail: KeyframeDetail; onSeek: (t: number) => void }) {
  const frames = detail.label?.frames ?? [];
  return (
    <div className="stages">
      {STAGES.map((s) => (
        <StageCard key={s.no} {...s} r={detail.validation[s.no]} clip={clip} frames={frames} kf={detail.t_us} onSeek={onSeek} />
      ))}
    </div>
  );
}

/** Lowest non-hallucination score of the 3 passes (what the stats call "thấp nhất"). */
export function minScore(detail: KeyframeDetail): number | null {
  const v = Object.values(detail.validation).flatMap((r) =>
    r?.ok && r.evaluation ? Object.entries(r.evaluation).filter(([k, x]) => typeof x === "number" && !k.includes("hallucination")).map(([, x]) => x as number) : [],
  );
  return v.length ? Math.min(...v) : null;
}

type Draft = { verdict: Verdict | null; note: string; corrected_coc: string };
const draftKey = (run: string, clip: string, t_us: number) => `tagdrive.review.${run}.${clip}.${t_us}`;
const fromEntry = (e: ReviewEntry | null): Draft => ({ verdict: e?.verdict ?? null, note: e?.note ?? "", corrected_coc: e?.corrected_coc ?? "" });
const same = (a: Draft, b: Draft) => a.verdict === b.verdict && a.note === b.note && a.corrected_coc === b.corrected_coc;

function loadDraft(key: string): Draft | null {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as Draft) : null;
  } catch {
    return null;
  }
}

function storeDraft(key: string, d: Draft | null) {
  try {
    if (d) localStorage.setItem(key, JSON.stringify(d));
    else localStorage.removeItem(key);
  } catch {
    /* private mode: the draft just is not kept */
  }
}

type FormProps = {
  run: string;
  clip: string;
  detail: KeyframeDetail;
  onSaved: (e: ReviewEntry, next: boolean) => void;
  hasNext: boolean;
  active?: boolean; // false while another keyframe loads: keys must not change this one
};

/** Verdict form: keys 1 / 2 / 3, draft kept in this browser until saved to review.yaml. */
export function ReviewForm({ run, clip, detail, onSaved, hasNext, active = true }: FormProps) {
  const key = draftKey(run, clip, detail.t_us);
  const saved = fromEntry(detail.review);
  const [d, setD] = useState<Draft>(() => loadDraft(key) ?? saved);
  const [state, setState] = useState<{ busy: boolean; msg: string | null; err: string | null }>({ busy: false, msg: null, err: null });
  const dirty = !same(d, saved);
  const ref = useRef(d);
  ref.current = d;

  useEffect(() => storeDraft(key, dirty ? d : null), [key, d, dirty]);

  const save = async (next: boolean) => {
    setState({ busy: true, msg: null, err: null });
    try {
      const e = await api.saveReview(run, clip, detail.t_us, ref.current);
      storeDraft(key, null);
      setState({ busy: false, msg: `Đã lưu vào review.yaml lúc ${new Date().toLocaleTimeString("vi-VN")}`, err: null });
      onSaved(e, next);
    } catch (e) {
      setState({ busy: false, msg: null, err: (e as Error).message });
    }
  };

  // 1 / 2 / 3 pick a verdict, Ctrl+Enter saves; not while typing
  useEffect(() => {
    if (!active) return;
    const onKey = (e: KeyboardEvent) => {
      const typing = (e.target as Element).closest?.("textarea, input, select");
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        void save(false);
        return;
      }
      if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
      const v = VERDICT_KEYS[Number(e.key) - 1];
      if (v) setD((x) => ({ ...x, verdict: v }));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, active]);

  return (
    <form className="rform" onSubmit={(e) => (e.preventDefault(), void save(false))}>
      <div className="verdicts" role="radiogroup" aria-label="Nhãn này: câu, quyết định và critical components">
        {VERDICT_KEYS.map((v, i) => (
          <button type="button" key={v} role="radio" aria-checked={d.verdict === v} className={`vbtn ${v}`} onClick={() => setD({ ...d, verdict: d.verdict === v ? null : v })}>
            <kbd>{i + 1}</kbd> {VERDICT_VI[v]}
          </button>
        ))}
      </div>
      <label>
        Ghi chú
        <textarea rows={2} value={d.note} onChange={(e) => setD({ ...d, note: e.target.value })} placeholder="vì sao sai / chưa chắc: câu, quyết định hay component nào (tuỳ chọn)" />
      </label>
      <label>
        Câu sửa
        <textarea rows={2} value={d.corrected_coc} onChange={(e) => setD({ ...d, corrected_coc: e.target.value })} placeholder="câu bạn sẽ viết thay câu của VLM (tuỳ chọn, tiếng Anh như câu gốc)" />
      </label>
      <div className="ractions">
        <button type="submit" className="primary" disabled={state.busy || !dirty}>
          Lưu
        </button>
        {hasNext && (
          <button type="button" disabled={state.busy} onClick={() => void save(true)}>
            Lưu và sang keyframe sau
          </button>
        )}
        <span className={state.err ? "err small" : "muted small"}>
          {state.err ?? state.msg ?? (dirty ? "nháp chưa lưu (giữ trong trình duyệt này)" : detail.review?.verdict ? "đã lưu" : "chưa duyệt")}
        </span>
      </div>
      <p className="muted small">Phím 1 / 2 / 3 chọn kết quả, Ctrl+Enter lưu. Câu của VLM không bị thay; mẫu C mang kết quả duyệt trong human_review.</p>
    </form>
  );
}
