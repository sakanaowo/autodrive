import { useEffect, useState } from "react";
import { clipLabel, getEstimate, getRun, startApiJob, type Estimate } from "../api";

interface Props { runId: string; hasKey: boolean; busy: boolean; onStarted: () => void }

const usd = (v: number | null) => (v === null ? "không rõ" : `$${v.toFixed(2)}`);

/** P2.2 + P2.3 cost gate: estimate first, then a button that carries the estimated total back to the server. */
export default function ApiConfirm({ runId, hasKey, busy, onStarted }: Props) {
  const [est, setEst] = useState<Estimate | null>(null);
  const [wait, setWait] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // overwrite is needed as soon as P2.2 or P2.3 has output, whichever of the two pages this is shown on
  const [hasOutput, setHasOutput] = useState(false);
  useEffect(() => {
    let live = true;
    getRun(runId).then((r) => {
      if (live) setHasOutput(r.steps.some((s) => (s.id === "P2.2" || s.id === "P2.3") && (s.status.how === "run" || s.status.how === "reuse")));
    }).catch(() => undefined);
    return () => { live = false; };
  }, [runId, busy]);

  const estimate = () => {
    setWait(true); setError(null);
    getEstimate(runId).then(setEst).catch((e: Error) => { setEst(null); setError(e.message); }).finally(() => setWait(false));
  };
  const call = () => {
    if (!est || est.total_usd === null) return;
    if (hasOutput && !window.confirm("P2.2 hoặc P2.3 đã có output. Câu CoC và lượt kiểm tra đã có (cot_*.yaml, dòng kiểm tra ok) được dùng lại, không gọi API lại: chỉ phần còn thiếu mới tốn tiền, nên chi phí thật có thể thấp hơn ước tính. Tiếp tục?")) return;
    setError(null);
    startApiJob(runId, ["p2.2", "p2.3"], est.total_usd, hasOutput).then(onStarted).catch((e: Error) => setError(e.message));
  };
  const known = est !== null && est.total_usd !== null && est.rows.every((r) => r.cost_usd !== null);
  const reason = !hasKey ? "Chưa có OPENAI_API_KEY" : busy ? "Đang có việc chạy" : !est ? "Cần ước tính trước" : !known ? "Không biết chi phí" : "";

  return (
    <section className="apiconfirm">
      <h2>Gọi API (tốn tiền)</h2>
      <p className="muted">P2.2 và P2.3 gửi ảnh lên OpenAI. Ước tính trước, rồi bấm gọi với đúng tổng đã ước tính.</p>
      <div className="actions">
        <button onClick={estimate} disabled={wait || busy}>{wait ? "Đang ước tính..." : "Ước tính"}</button>
        <button className="danger" onClick={call} disabled={!!reason} title={reason}>
          Gọi API{known ? ` (${usd(est!.total_usd)})` : ""}
        </button>
        {reason && <span className="muted">{reason}</span>}
      </div>
      {error && <p className="error">{error}</p>}
      {est && (
        <table className="kv estimate">
          <thead><tr><th>Clip</th><th>t (s)</th><th>Ảnh</th><th>Token vào</th><th>Token ra</th><th>Chi phí</th></tr></thead>
          <tbody>
            {est.rows.map((r) => (
              <tr key={`${r.clip_id}-${r.t_us}`}>
                <td>{clipLabel(r.clip_id)}</td><td className="mono">{(r.t_us / 1e6).toFixed(2)}</td><td className="mono">{r.images}</td>
                <td className="mono">{r.input_tokens}</td><td className="mono">{r.output_tokens}</td><td className="mono">{usd(r.cost_usd)}</td>
              </tr>
            ))}
            <tr><th colSpan={5}>Tổng</th><td className="mono"><strong>{usd(est.total_usd)}</strong></td></tr>
          </tbody>
        </table>
      )}
    </section>
  );
}
