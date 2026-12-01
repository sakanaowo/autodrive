import { frameByIdxUrl, type CocItem } from "../api";
import { fmtS } from "../components/Timeline";
import { useCoc } from "../hooks";
import { num, type StepViewProps } from "./common";

const FRONT = "CAM_P_F";
const STAGE_TEXT: [keyof CocItem["scores"], string][] = [
  ["stage1", "Lượt 1: bằng chứng hình ảnh (2 s lịch sử)"],
  ["stage2", "Lượt 2: hành vi (6 s tương lai)"],
  ["stage3", "Lượt 3: quan hệ nhân quả (8 s)"],
];
const SCORE_TEXT: Record<string, string> = {
  visual_evidence_score: "bằng chứng hình ảnh",
  scene_factor_hallucination_score: "bịa yếu tố cảnh",
  behavior_match_score: "khớp hành vi",
  longitudinal_match_score: "khớp dọc",
  lateral_match_score: "khớp ngang",
  behavior_hallucination_score: "bịa hành vi",
  decision_supported_by_video: "quyết định có trong video",
  causal_evidence_score: "bằng chứng nhân quả",
  causal_consistency_score: "nhất quán nhân quả",
  causal_hallucination_score: "bịa nhân quả",
};

export function FrameStrip({ runId, item, w = 320 }: { runId: string; item: CocItem; w?: number }) {
  if (!item.frames.length) return <p className="muted">Không chọn được frame cho keyframe này.</p>;
  return (
    <div className="gallery cocframes">
      {item.frames.map((f, i) => (
        <figure key={i} className="plain">
          <img loading="lazy" src={frameByIdxUrl(runId, item.clip_id, FRONT, f.idx, w)} alt={`Camera trước tại ${f.t_s.toFixed(2)} s`} />
          <figcaption className="mono muted">{fmtS(f.t_s)} ({f.t_s - item.t_s >= 0 ? "+" : ""}{(f.t_s - item.t_s).toFixed(1)})</figcaption>
        </figure>
      ))}
    </div>
  );
}

/** A decision value the VLM wrote as "None" (no action) reads "không có". */
const decisionText = (v: string) => (v.trim().toLowerCase() === "none" ? "không có" : v);

export function Decision({ item }: { item: CocItem }) {
  const s = item.structured;
  if (!s) return <p className="muted">Nhãn kiểu repo: chỉ có câu, không có quyết định và thành phần.</p>;
  const d = s.driving_decision;
  return (
    <table className="kv">
      <tbody>
        <tr><th>Quyết định dọc</th><td>{decisionText(d.longitudinal)}</td></tr>
        <tr><th>Quyết định ngang</th><td>{decisionText(d.lateral)}{d.lateral_direction.toLowerCase() !== "none" ? ` (${d.lateral_direction})` : ""}</td></tr>
        <tr><th>Thành phần quan trọng</th>
          <td>{s.critical_components.map((c, i) => (
            <div key={i}>[{c.category}] {c.description}{c.uncertainty !== "none" ? <span className="muted"> (không chắc: {c.uncertainty})</span> : null}</div>
          ))}</td></tr>
      </tbody>
    </table>
  );
}

export function Sentence({ item }: { item: CocItem }) {
  const fixed = item.review.corrected_coc;
  return (
    <div className="cocsentence">
      <p><strong>Câu của VLM:</strong> {item.sentence}</p>
      {fixed && <p><strong>Người sửa{item.review.reviewer ? ` (${item.review.reviewer})` : ""}:</strong> {fixed}</p>}
    </div>
  );
}

function useItems(runId: string, clip: string) {
  const { data, error } = useCoc(runId);
  return { items: data?.filter((i) => i.clip_id === clip) ?? null, error };
}

function Status({ items, error }: { items: CocItem[] | null; error: string | null }) {
  if (error) return <p className="error">Không tải được nhãn CoC: {error}</p>;
  if (!items) return <p className="muted">Đang tải...</p>;
  if (!items.length) return <p className="muted">Clip này chưa có nhãn CoC.</p>;
  return null;
}

/** P2.2: per keyframe, the 16 input frames, the meta-action text the VLM got, and the label it wrote. */
export function P22View({ runId, clip }: StepViewProps) {
  const { items, error } = useItems(runId, clip);
  if (!items?.length) return <Status items={items} error={error} />;
  return (
    <section className="view">
      <h2 className="first">{items.length} keyframe có nhãn</h2>
      {items.map((it) => (
        <div key={it.t_us} className="coccard">
          <h3>Keyframe {fmtS(it.t_s)}</h3>
          <FrameStrip runId={runId} item={it} />
          <details>
            <summary>Meta-action theo ảnh (đưa vào prompt)</summary>
            <pre className="mono">{it.meta_action_text}</pre>
          </details>
          <Sentence item={it} />
          <Decision item={it} />
        </div>
      ))}
    </section>
  );
}

export function ScoreTable({ item }: { item: CocItem }) {
  return (
    <>
      {STAGE_TEXT.map(([k, title]) => {
        const sc = Object.entries(item.scores[k]);
        return (
          <div key={k} className="cocstage">
            <h4>{title}</h4>
            {sc.length ? (
              <table className="kv"><tbody>
                {sc.map(([name, v]) => <tr key={name}><th>{SCORE_TEXT[name] ?? name}</th><td className="mono">{num(v)}</td></tr>)}
              </tbody></table>
            ) : <p className="muted">Chưa có điểm.</p>}
            {item.explanations[k] && <p className="muted">VLM giải thích: {item.explanations[k]}</p>}
          </div>
        );
      })}
    </>
  );
}

/** P2.3: the 3 self-check passes of each label, with the VLM's explanation. */
export function P23View({ runId, clip }: StepViewProps) {
  const { items, error } = useItems(runId, clip);
  if (!items?.length) return <Status items={items} error={error} />;
  return (
    <section className="view">
      <h2 className="first">Điểm tự kiểm của {items.length} câu</h2>
      <p className="muted">Điểm chỉ để máy cảnh báo "cần người xem"; "sai" luôn là kết quả của người duyệt (P2.4).</p>
      {items.map((it) => (
        <div key={it.t_us} className="coccard">
          <h3>Keyframe {fmtS(it.t_s)}</h3>
          <Sentence item={it} />
          <ScoreTable item={it} />
        </div>
      ))}
    </section>
  );
}
