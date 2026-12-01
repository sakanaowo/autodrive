import { useState } from "react";
import { addClip } from "../api";

interface Props { onClose: () => void; onAdded: (clipId: string) => void }

export default function AddClipDialog({ onClose, onAdded }: Props) {
  const [path, setPath] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [missing, setMissing] = useState<string[]>([]);
  const [done, setDone] = useState<string | null>(null);

  const submit = () => {
    setError(null); setMissing([]);
    addClip(path.trim()).then((r) => { setDone(r.clip_id); onAdded(r.clip_id); })
      .catch((e: Error & { missing?: string[] }) => { setError(e.message); setMissing(e.missing ?? []); });
  };

  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label="Thêm clip">
      <div className="modalbox">
        <h2>Thêm clip</h2>
        <p className="muted">Nhập đường dẫn tuyệt đối tới thư mục clip thô trên máy. Web chỉ tạo liên kết (symlink) trong data/raw, không chép.</p>
        <input className="pathinput mono" value={path} onChange={(e) => setPath(e.target.value)} placeholder="/đường/dẫn/20260303_0900_VF6_01_..." />
        {error && <p className="error">{error}</p>}
        {missing.length > 0 && <ul className="error">{missing.map((m) => <li key={m} className="mono">{m}</li>)}</ul>}
        {done && <p>Đã thêm <span className="mono">{done}</span>.</p>}
        <div className="actions">
          <button onClick={submit} disabled={!path.trim()}>Kiểm tra và thêm</button>
          <button className="plain" onClick={onClose}>Đóng</button>
        </div>
      </div>
    </div>
  );
}
