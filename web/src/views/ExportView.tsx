import { useEffect, useState } from "react";
import { clipLabel, exportSamples, getSamples, type ExportResult, type SampleList } from "../api";

type Pick = "all" | "n" | "ids";

/** "Xuất mẫu": pack the samples of a phase into a folder that reads on its own (`pack_phase1`). */
export default function ExportView({ runId }: { runId: string }) {
  const [phase, setPhase] = useState(1);
  const [pick, setPick] = useState<Pick>("all");
  const [n, setN] = useState(4);
  const [checked, setChecked] = useState<Set<string>>(new Set());
  const [list, setList] = useState<SampleList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ExportResult | null>(null);

  useEffect(() => {
    setList(null); setChecked(new Set()); setResult(null); setError(null);
    if (phase === 0) return;
    let live = true;
    getSamples(runId, phase as 1 | 2).then((l) => live && setList(l)).catch((e: Error) => live && setError(
      /^404/.test(e.message) ? `Chưa có mẫu phase ${phase} trong run này (chạy ${phase === 1 ? "P1.1" : "P2.5"} trước).` : e.message));
    return () => { live = false; };
  }, [runId, phase]);

  const count = list?.count ?? 0;
  const body = pick === "all" ? { phase } : pick === "n" ? { phase, n } : { phase, ids: [...checked] };
  const invalid = !list || (pick === "n" && !(n >= 1 && n <= count)) || (pick === "ids" && checked.size === 0);

  const run = async () => {
    setBusy(true); setError(null); setResult(null);
    try { setResult(await exportSamples(runId, body)); } catch (e) { setError((e as Error).message); }
    setBusy(false);
  };
  const toggle = (id: string) => setChecked((s) => { const x = new Set(s); if (x.has(id)) x.delete(id); else x.add(id); return x; });

  return (
    <section className="step-page">
      <h2>Xuất mẫu</h2>
      <p>Đóng mẫu train thành một thư mục tự chứa (ảnh, calibration, <code>dataset.json</code>, <code>samples.jsonl</code>, <code>arrays/</code>), chép được sang máy khác.</p>
      <div className="actions">
        <label>Phase{" "}
          <select value={phase} onChange={(e) => setPhase(Number(e.target.value))}>
            <option value={0}>0</option><option value={1}>1</option><option value={2}>2</option>
          </select>
        </label>
      </div>
      {phase === 0 && <p className="muted">Chưa có mẫu phase 0.</p>}
      {phase !== 0 && (
        <>
          <div className="actions">
            <label><input type="radio" checked={pick === "all"} onChange={() => setPick("all")} /> Tất cả{list ? ` (${count})` : ""}</label>
            <label><input type="radio" checked={pick === "n"} onChange={() => setPick("n")} /> N mẫu rải đều{" "}
              <input type="number" min={1} max={count || undefined} value={n} disabled={pick !== "n"}
                onChange={(e) => setN(Number(e.target.value))} style={{ width: 70 }} /></label>
            <label><input type="radio" checked={pick === "ids"} onChange={() => setPick("ids")} /> Tick tay{pick === "ids" ? ` (${checked.size})` : ""}</label>
          </div>
          {pick === "ids" && list && (
            <table className="grid">
              <thead><tr><th /><th>Clip</th><th>t0 (s)</th>{phase === 2 && <th>Nguồn CoC</th>}</tr></thead>
              <tbody>
                {list.items.map((it) => (
                  <tr key={it.id}>
                    <td><input type="checkbox" checked={checked.has(it.id)} onChange={() => toggle(it.id)} /></td>
                    <td title={it.clip_id}>{clipLabel(it.clip_id)}</td>
                    <td>{it.t0_s.toFixed(2)}</td>
                    {phase === 2 && <td>{it.cot_source ?? "–"}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <div className="actions"><button className="plain" disabled={busy || invalid} onClick={run}>{busy ? "Đang xuất..." : "Xuất"}</button></div>
        </>
      )}
      {error && <p className="error">{error}</p>}
      {result && (
        <div>
          <p>Đã xuất {result.count} mẫu vào <code>{result.out_dir}</code></p>
          <p className="muted">Đọc bằng <code>Phase1Collator</code>, xem <code>docs/training_handoff.md</code></p>
        </div>
      )}
    </section>
  );
}
