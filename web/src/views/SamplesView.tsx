import { useMemo } from "react";
import { frameByIdxUrl, type SampleDetail, type SampleItem } from "../api";
import { fmtS } from "../components/Timeline";
import TokenStrip from "../components/TokenStrip";
import TrajectoryPlot from "../components/TrajectoryPlot";
import { CAMERA_ORDER } from "../components/CameraGrid";
import { useCursor, useDebounced, useSample, useSamples } from "../hooks";
import { num, type StepViewProps } from "./common";

type Phase = 1 | 2;

const SOURCE_TEXT: Record<string, string> = { vlm: "VLM, người duyệt ok", human_corrected: "người sửa" };
const HISTORY_BINS = 1000, FUTURE_BINS = 3000;

/** Move the page to another clip and time (the hash is the page state). */
function goTo(clip: string, t: number) {
  const [path, q = ""] = window.location.hash.split("?");
  const params = new URLSearchParams(q);
  params.set("clip", clip);
  params.set("t", t.toFixed(2));
  window.location.hash = `${path}?${params.toString()}`;
}

function nearest(items: SampleItem[], t: number): SampleItem | null {
  let best: SampleItem | null = null;
  for (const it of items) if (!best || Math.abs(it.t0_s - t) < Math.abs(best.t0_s - t)) best = it;
  return best;
}

function Summary({ summary }: { summary: Record<string, unknown> }) {
  const err = summary.future_xy_err_max_m as { median: number; max: number } | null | undefined;
  return (
    <table className="kv">
      <tbody>
        <tr><th>Số mẫu</th><td>{String(summary.num_samples ?? "–")}</td></tr>
        <tr><th>Lệch xy giữa tương lai giải mã từ token và tương lai thật</th>
          <td>{err ? `trung vị ${num(err.median, 3)} m, lớn nhất ${num(err.max, 3)} m` : "–"}</td></tr>
        <tr><th>Lệch z (z không mã hoá)</th><td>{num(summary.future_z_drop_max_m as number | undefined, 3)} m lớn nhất</td></tr>
        <tr><th>Token chạm biên bin</th><td>{String(summary.saturated_tokens ?? "–")}</td></tr>
      </tbody>
    </table>
  );
}

const CHECK_TEXT: Record<string, string> = {
  future_xy_err_max_m: "Lệch xy lớn nhất sau khi giải mã (m)",
  future_z_drop_m: "Độ cao tương lai thay đổi (m)",
  saturated_tokens: "Token chạm biên bin",
};

/** One sample: 8 cameras x 4 frames, the trajectory, the tokens, its checks (and the CoC sentence in phase 2). */
function SampleDetailView({ runId, phase, d }: { runId: string; phase: Phase; d: SampleDetail }) {
  const cams = CAMERA_ORDER.filter(([c]) => d.cameras.includes(c));
  return (
    <>
      {phase === 2 && d.cot && (
        <blockquote className="cot"><span className="muted">Câu CoC trước quỹ đạo:</span> {d.cot}</blockquote>
      )}
      <h2>8 camera × 4 frame quanh t0 = {fmtS(d.t0_s)}</h2>
      <div className="framegrid">
        {cams.map(([cam, caption]) => (
          <div key={cam} className="framerow">
            <div className="framecap">{caption} <span className="mono muted">{cam}</span></div>
            {d.frames[cam].map((f, i) => (
              <figure key={i} className="plain">
                <img loading="lazy" src={frameByIdxUrl(runId, d.clip_id, cam, f.idx, 240)} alt={`${caption}, frame ${i}`} />
                <figcaption className="mono muted">frame {i} · {fmtS(f.t_s)}</figcaption>
              </figure>
            ))}
          </div>
        ))}
      </div>
      <div className="media-pair">
        <div>
          <h2>Quỹ đạo</h2>
          <TrajectoryPlot history={d.history_xyz} future={d.future_xyz} decoded={d.decoded_future_xyz} />
          {d.decoded_error && (
            <p className="muted">Không giải mã được token tương lai: {d.decoded_error}. Hình chỉ có quỹ đạo thật.</p>
          )}
        </div>
        <div>
          <h2>Kiểm tra của mẫu</h2>
          <table className="kv">
            <tbody>
              {Object.entries(d.checks).map(([k, v]) => <tr key={k}><th>{CHECK_TEXT[k] ?? k}</th><td>{String(v)}</td></tr>)}
            </tbody>
          </table>
        </div>
      </div>
      <h2>Token</h2>
      <TokenStrip title="Quá khứ" tokens={d.history_tokens} bins={HISTORY_BINS} group={3}
        names={["x", "y", "z"]} stepName="bước dịch" />
      <TokenStrip title="Tương lai" tokens={d.future_tokens} bins={FUTURE_BINS} group={2}
        names={["gia tốc", "độ cong"]} stepName="bước" />
    </>
  );
}

function SamplesView({ runId, clip, phase }: StepViewProps & { phase: Phase }) {
  const { data: list, error } = useSamples(runId, phase);
  const [cursor, setCursor] = useCursor();
  const mine = useMemo(() => (list?.items ?? []).filter((i) => i.clip_id === clip), [list, clip]);
  const selected = nearest(mine, cursor);
  const id = useDebounced(selected?.id ?? null, 150);
  const { data: detail, error: detailError } = useSample(runId, phase, id);

  if (error) return <p className="error">Không tải được danh sách mẫu: {error}</p>;
  if (!list) return <p className="muted">Đang tải...</p>;
  const index = selected ? mine.indexOf(selected) : 0;

  return (
    <section className="view">
      <h2 className="first">{list.count} mẫu{phase === 2 ? `, ${list.skipped?.length ?? 0} câu bị bỏ` : ""}</h2>
      <Summary summary={list.checks_summary} />

      {phase === 2 && (
        <>
          <h2>Mẫu</h2>
          <table className="grid">
            <thead><tr><th>Clip</th><th>t0</th><th>Nguồn câu</th><th>Câu CoC</th></tr></thead>
            <tbody>
              {list.items.map((it) => (
                <tr key={it.id} className={`clickable${it.id === selected?.id ? " active" : ""}`}
                  onClick={() => goTo(it.clip_id, it.t0_s)}>
                  <td className="mono">{it.clip_id.slice(4, 6)}/{it.clip_id.slice(6, 8)}</td>
                  <td className="mono">{fmtS(it.t0_s)}</td>
                  <td>{SOURCE_TEXT[it.cot_source ?? ""] ?? it.cot_source ?? "–"}</td>
                  <td>{it.cot}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h2>Câu bị bỏ</h2>
          {list.skipped?.length ? (
            <table className="grid">
              <thead><tr><th>Clip</th><th>t0</th><th>Lý do</th><th>Câu của VLM</th></tr></thead>
              <tbody>
                {list.skipped.map((s, i) => (
                  <tr key={i}>
                    <td className="mono">{s.clip_id.slice(4, 6)}/{s.clip_id.slice(6, 8)}</td>
                    <td className="mono">{fmtS(s.t0_s)}</td>
                    <td>{s.reason}</td>
                    <td>{s.vlm_cot}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : <p className="muted">Không có: mọi câu đã duyệt đều thành mẫu.</p>}
        </>
      )}

      {phase === 1 && mine.length > 0 && (
        <>
          <h2>Chọn mẫu của clip này</h2>
          <div className="sampleslider">
            <input type="range" min={0} max={mine.length - 1} value={index} aria-label="Chọn mẫu theo t0"
              onChange={(e) => setCursor(mine[Number(e.target.value)].t0_s)} />
            <span className="mono">{selected ? fmtS(selected.t0_s) : "–"} · mẫu {index + 1}/{mine.length}</span>
          </div>
        </>
      )}

      {mine.length === 0 && <p className="muted">Clip này không có mẫu.</p>}
      {detailError && <p className="error">Không tải được mẫu: {detailError}</p>}
      {detail && detail.id === selected?.id && <SampleDetailView runId={runId} phase={phase} d={detail} />}
      {selected && !detail && !detailError && <p className="muted">Đang tải mẫu...</p>}
    </section>
  );
}

export const P11View = (p: StepViewProps) => <SamplesView {...p} phase={1} />;
export const P25View = (p: StepViewProps) => <SamplesView {...p} phase={2} />;
