import { useState } from "react";
import { putReview, type CocItem, type CocReview } from "../api";
import { fmtS } from "../components/Timeline";
import { useCoc } from "../hooks";
import { Decision, FrameStrip, ScoreTable } from "./CocView";
import type { StepViewProps } from "./common";

const REVIEWER_KEY = "tagdrive.reviewer";
const VERDICTS: [string, string][] = [["", "chưa duyệt"], ["ok", "ok: câu đúng"], ["wrong", "wrong: câu sai"], ["unsure", "unsure: chưa chắc"]];

function savedReviewer(): string {
  try { return localStorage.getItem(REVIEWER_KEY) ?? ""; } catch { return ""; }
}
function rememberReviewer(name: string) {
  try { localStorage.setItem(REVIEWER_KEY, name); } catch { /* storage unavailable: the name is just not remembered */ }
}

type Save = { kind: "idle" } | { kind: "saving" } | { kind: "saved" } | { kind: "error"; msg: string };

function ReviewCard({ runId, item }: { runId: string; item: CocItem }) {
  const [form, setForm] = useState<CocReview>(() => ({ ...item.review, reviewer: item.review.reviewer || savedReviewer() }));
  const [save, setSave] = useState<Save>({ kind: "idle" });
  const set = (patch: Partial<CocReview>) => { setForm((f) => ({ ...f, ...patch })); setSave({ kind: "idle" }); };

  const onSave = async () => {
    setSave({ kind: "saving" });
    try {
      await putReview(runId, item, form);
      if (form.reviewer) rememberReviewer(form.reviewer);
      setSave({ kind: "saved" });
    } catch (e) {
      setSave({ kind: "error", msg: (e as Error).message });
    }
  };

  return (
    <div className="coccard">
      <h3>Keyframe {fmtS(item.t_s)}</h3>
      <FrameStrip runId={runId} item={item} w={240} />
      <p><strong>Câu của VLM:</strong> {item.sentence}</p>
      <Decision item={item} />
      <details><summary>Điểm tự kiểm của VLM</summary><ScoreTable item={item} /></details>
      <div className="reviewform">
        <label>Kết quả
          <select value={form.verdict ?? ""} onChange={(e) => set({ verdict: (e.target.value || null) as CocReview["verdict"] })}>
            {VERDICTS.map(([v, text]) => <option key={v} value={v}>{text}</option>)}
          </select>
        </label>
        <label>Người duyệt
          <input value={form.reviewer ?? ""} onChange={(e) => set({ reviewer: e.target.value })} />
        </label>
        <label className="wide">Ghi chú
          <textarea rows={2} value={form.note} onChange={(e) => set({ note: e.target.value })} />
        </label>
        <label className="wide">Câu sửa (để trống nếu không sửa)
          <textarea rows={2} value={form.corrected_coc} onChange={(e) => set({ corrected_coc: e.target.value })} />
        </label>
        <div className="wide saverow">
          <button type="button" onClick={onSave} disabled={save.kind === "saving"}>Lưu</button>
          {save.kind === "saving" && <span className="muted">Đang lưu...</span>}
          {save.kind === "saved" && <span className="saved">Đã lưu</span>}
          {save.kind === "error" && <span className="error">Không lưu được: {save.msg}</span>}
        </div>
      </div>
    </div>
  );
}

/** P2.4: one card per keyframe with the evidence and a form; each Lưu replaces exactly that entry of review.yaml. */
export default function ReviewView({ runId, clip }: StepViewProps) {
  const { data, error } = useCoc(runId);
  if (error) return <p className="error">Không tải được nhãn CoC: {error}</p>;
  if (!data) return <p className="muted">Đang tải...</p>;
  const items = data.filter((i) => i.clip_id === clip);
  if (!items.length) return <p className="muted">Clip này chưa có nhãn CoC.</p>;
  const done = items.filter((i) => i.review.verdict).length;
  return (
    <section className="view">
      <h2 className="first">Duyệt {items.length} câu ({done} đã có kết quả khi mở trang)</h2>
      {items.map((it) => <ReviewCard key={`${runId}/${it.clip_id}/${it.t_us}`} runId={runId} item={it} />)}
    </section>
  );
}
