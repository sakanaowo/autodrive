import { useEffect, useState } from "react";
import { clipLabel, createRun, getRawClips } from "../api";

interface Props { onClose: () => void; onCreated: (runId: string) => void }

const MODE_TEXT = {
  smoke: "smoke: thử nhanh, train QLoRA trên vài mẫu. Mọi bước khác giống full.",
  full: "full: có thêm bước chia tập (T4) và pack train đầy đủ.",
} as const;

export default function NewRunDialog({ onClose, onCreated }: Props) {
  const [mode, setMode] = useState<keyof typeof MODE_TEXT>("smoke");
  const [clips, setClips] = useState<string[] | null>(null);
  const [chosen, setChosen] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getRawClips().then((c) => { const ids = c.map((x) => x.clip_id); setClips(ids); setChosen(new Set(ids)); })
      .catch((e: Error) => setError(e.message));
  }, []);

  const toggle = (c: string) => setChosen((s) => { const n = new Set(s); if (n.has(c)) n.delete(c); else n.add(c); return n; });
  const submit = () => createRun(mode, [...chosen]).then((r) => onCreated(r.run_id)).catch((e: Error) => setError(e.message));

  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label="Run mới">
      <div className="modalbox">
        <h2>Run mới</h2>
        <fieldset>
          <legend>Mode</legend>
          {(Object.keys(MODE_TEXT) as (keyof typeof MODE_TEXT)[]).map((m) => (
            <label key={m} className="radio"><input type="radio" checked={mode === m} onChange={() => setMode(m)} /> {MODE_TEXT[m]}</label>
          ))}
        </fieldset>
        <fieldset>
          <legend>Clip</legend>
          {clips === null && !error && <p className="muted">Đang tải...</p>}
          {clips?.length === 0 && <p className="muted">data/raw chưa có clip. Dùng "Thêm clip" trước.</p>}
          {clips?.map((c) => (
            <label key={c} className="radio"><input type="checkbox" checked={chosen.has(c)} onChange={() => toggle(c)} /> {clipLabel(c)} <span className="muted mono">{c}</span></label>
          ))}
        </fieldset>
        {error && <p className="error">{error}</p>}
        <div className="actions">
          <button onClick={submit} disabled={chosen.size === 0}>Tạo run</button>
          <button className="plain" onClick={onClose}>Đóng</button>
        </div>
      </div>
    </div>
  );
}
