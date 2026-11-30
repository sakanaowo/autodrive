// B -> C: the labels of a run, the C sample written for one keyframe (CoC, verdict, action), and the
// button that rebuilds the C samples from files on disk.
import { useEffect, useState } from "react";
import { api, type Job, type LabelItem, type Labels, type SampleC } from "../api";
import { SeriesPlot, type Mark } from "./Plots";
import { VERDICT_VI, kfSources } from "./Label";
import { clipShort } from "../session";

const GOOD = 0.7; // same threshold as the score bars

/** Lowest score of one pass (hallucination scores left out: low is good there). */
export function evalMin(ev: Record<string, number | string> | null | undefined): number | null {
  if (!ev) return null;
  const v = Object.entries(ev)
    .filter(([k, x]) => typeof x === "number" && !k.includes("hallucination"))
    .map(([, x]) => x as number);
  return v.length ? Math.min(...v) : null;
}

function ScoreCell({ v, title }: { v: number | null | undefined; title?: string }) {
  if (v === null || v === undefined)
    return (
      <td className="num muted" title={title}>
        chưa chạy
      </td>
    );
  return (
    <td className={`num${v < GOOD ? " low" : ""}`} title={title}>
      {v.toFixed(2)}
    </td>
  );
}

const sampleState = (it: LabelItem) => (!it.sample ? "chưa có" : it.sample.stale ? "cần dựng lại" : "khớp");

/** Every label of the clip in the run: sentence, lowest score of each pass, verdict, state of its C sample. */
type PickLabel = (t_us: number, clip?: string) => void;

export function LabelsTable({ items, kf, onPick, showClip = false }: { items: LabelItem[]; kf: number | null; onPick: PickLabel; showClip?: boolean }) {
  if (!items.length) return <p className="muted">Lần chạy này chưa có CoC trace nào cho clip.</p>;
  return (
    <table className="kftable cars labels">
      <thead>
        <tr>
          {showClip && <th>clip</th>}
          <th className="num">keyframe (s)</th>
          <th>nguồn</th>
          <th>câu CoC của VLM</th>
          <th className="num" title="lượt 1: bằng chứng">L1</th>
          <th className="num" title="lượt 2: hành vi">L2</th>
          <th className="num" title="lượt 3: nguyên nhân">L3</th>
          <th>người duyệt</th>
          <th>mẫu C</th>
        </tr>
      </thead>
      <tbody>
        {items.map((it) => (
          <tr key={`${it.clip_id}.${it.t_us}`} className={`go${it.t_us === kf ? " hot" : ""}`} onClick={() => onPick(it.t_us, it.clip_id)} aria-selected={it.t_us === kf}>
            {showClip && <td className="src">{clipShort(it.clip_id)}</td>}
            <td className="num">{(it.t_us / 1e6).toFixed(2)}</td>
            <td className="src">{kfSources(it)}</td>
            <td className="sent" title={it.coc}>
              {it.coc}
            </td>
            {(["1", "2", "3"] as const).map((n) => (
              <ScoreCell key={n} v={it.stages[n]?.min} title={it.stages[n]?.explanation ?? undefined} />
            ))}
            <td className={it.verdict === "wrong" ? "bad-ink" : undefined} title={it.note || undefined}>
              {it.verdict ? VERDICT_VI[it.verdict] : "chưa duyệt"}
            </td>
            <td className={it.sample?.stale || !it.sample ? "bad-ink" : undefined}>{sampleState(it)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/**
 * Rebuilds the C samples of every clip of the run from files on disk (no API call), so new verdicts in
 * review.yaml reach `human_review`. Polls the job until it ends, then `onDone` refetches.
 */
export function RebuildBar({ run, labels, onDone }: { run: string; labels: Labels | null; onDone: () => void }) {
  const [job, setJob] = useState<Job | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const busy = job !== null && (job.state === "queued" || job.state === "running");
  useEffect(() => {
    if (!job || !busy) return;
    const timer = setTimeout(() => {
      api
        .job(job.id)
        .then((j) => {
          setJob(j);
          if (j.state === "done") onDone();
        })
        .catch((e: Error) => setErr(e.message));
    }, 500);
    return () => clearTimeout(timer);
  }, [job, busy, onDone]);
  useEffect(() => {
    setJob(null);
    setErr(null);
  }, [run]);

  const start = () => {
    setErr(null);
    api
      .rebuild(run)
      .then(({ job_id }) => setJob({ id: job_id, kind: "rebuild", state: "queued", progress: null, result: null, error: null }))
      .catch((e: Error) => setErr(e.message));
  };
  const need = labels?.needs_rebuild ?? 0;
  const p = job?.progress;
  const how = `Không gọi API. Ghi đè samples/<t>.npz + .json của mọi clip trong lần chạy ${run}, thêm một dòng offline vào run.yaml.`;
  return (
    <div className={`rebuild${need ? " need" : ""}`}>
      <button className={need ? "btn primary" : "btn"} onClick={start} disabled={busy} title={how}>
        {busy ? "Đang dựng lại..." : "Dựng lại mẫu C"}
      </button>
      <span>
        {busy ? (
          <>Đang dựng lại{p ? `: ${p[0]}/${p[1]} clip` : ""}.</>
        ) : job?.state === "error" ? (
          <b className="bad-ink">Lỗi: {job.error}</b>
        ) : need ? (
          <>
            <b>{need} mẫu C còn mang kết quả duyệt cũ.</b> Kết quả duyệt chỉ được chép vào mẫu C lúc dựng mẫu, nên sau khi duyệt cần dựng lại.
          </>
        ) : labels ? (
          <>Mẫu C đã mang kết quả duyệt mới nhất.</>
        ) : null}
        {err && <b className="bad-ink"> {err}</b>}
      </span>
    </div>
  );
}

const kb = (n: number) => `${(n / 1024).toFixed(1)} kB`;

/** The JSON part of the C sample: reason (CoC, sources, scores), verdict, label settings, files. */
export function SampleCCard({ s }: { s: SampleC }) {
  const m = s.meta;
  const hr = m.human_review;
  return (
    <>
      <blockquote className="coc-q">{m.cot}</blockquote>
      <dl className="cmeta">
        <dt>human_review</dt>
        <dd>
          {hr?.verdict ? <b className={hr.verdict === "wrong" ? "bad-ink" : undefined}>{VERDICT_VI[hr.verdict]}</b> : "chưa duyệt"}
          {hr?.note && <span className="muted"> ({hr.note})</span>}
          {s.stale && <b className="bad-ink"> review.yaml đã khác: bấm Dựng lại mẫu C</b>}
        </dd>
        {hr?.corrected_coc && (
          <>
            <dt>câu người sửa</dt>
            <dd>{hr.corrected_coc}</dd>
          </>
        )}
        <dt>nguồn keyframe</dt>
        <dd>{kfSources({ sources: m.keyframe.sources ?? [] }) || "không ghi"}</dd>
        <dt>điểm thấp nhất</dt>
        <dd>
          {[1, 2, 3].map((n) => {
            const v = evalMin(m.validation[`stage${n}`]);
            return (
              <span key={n} className={v !== null && v < GOOD ? "bad-ink" : undefined}>
                L{n} {v === null ? "chưa chạy" : v.toFixed(2)}
                {n < 3 ? ", " : ""}
              </span>
            );
          })}
        </dd>
        <dt>nhãn từ</dt>
        <dd>
          {m.label.model ?? "?"}, effort {m.label.reasoning_effort ?? "?"}, meta-action ngang trong prompt: {m.label.feed_lateral_meta_action ? "có" : "không"}
        </dd>
        <dt>action</dt>
        <dd>
          {m.action_space.name}, {m.action_space.n_waypoints} mốc × {m.action_space.dt} s, {m.action_space.normalized ? "đã chuẩn hoá" : "chưa chuẩn hoá"}
        </dd>
        <dt>file</dt>
        <dd>
          samples/{s.files.npz} ({kb(s.files.npz_bytes)}), {s.files.json} ({kb(s.files.json_bytes)}); {s.n_image_files} đường dẫn JPG, không chép ảnh
        </dd>
      </dl>
    </>
  );
}

/** One column of the action (64 steps of 0.1 s after the keyframe), on the clip time axis. */
export function ActionPlot({ s, col, t, onSeek }: { s: SampleC; col: "accel_mps2" | "curvature_1pm"; t: number; onSeek: (t: number) => void }) {
  if (!s.action) return <p className="muted">Mẫu này không có action.</p>;
  const k0 = s.t_us / 1e6;
  const ts = [k0, ...s.future_t.map((x) => k0 + x)];
  const vs = s.action[col];
  const marks: Mark[] = [{ t: k0, ok: true, label: "keyframe" }];
  // the first value sits at t0 + 0.1 s: repeat it at t0 so the curve starts at the keyframe line
  return <SeriesPlot ts={ts} vs={[vs[0], ...vs]} t={t} onSeek={onSeek} unit={col === "accel_mps2" ? "m/s²" : "1/m"} marks={marks} />;
}

/** Arrays in the .npz with shape and type. */
export function ArraysTable({ s }: { s: SampleC }) {
  const DESC: Record<string, string> = {
    action: "64 × (gia tốc m/s², độ cong 1/m), chưa chuẩn hoá",
    ego_history_xyz: "16 mốc quá khứ, hệ xe lúc keyframe (m)",
    ego_history_rot: "hướng tại 16 mốc quá khứ",
    ego_history_tvals: "−1.5 … 0 s",
    ego_future_xyz: "64 mốc tương lai, hệ xe lúc keyframe (m)",
    ego_future_rot: "hướng tại 64 mốc tương lai",
    ego_future_tvals: "0.1 … 6.4 s",
    absolute_timestamps: "thời điểm thật của từng ảnh (µs)",
    relative_timestamps: "giây từ camera_tmin",
    image_frame_idx: "chỉ số frame JPG của từng camera",
  };
  return (
    <table className="kftable cars">
      <thead>
        <tr>
          <th>mảng trong .npz</th>
          <th className="num">kích thước</th>
          <th>kiểu</th>
          <th>là gì</th>
        </tr>
      </thead>
      <tbody>
        {s.arrays.map((a) => (
          <tr key={a.name}>
            <td>
              <code>{a.name}</code>
            </td>
            <td className="num">{a.shape.join(" × ")}</td>
            <td>{a.dtype}</td>
            <td>{DESC[a.name] ?? ""}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
