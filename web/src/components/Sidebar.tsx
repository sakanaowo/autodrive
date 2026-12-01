import type { Step } from "../api";
import { statusText } from "../api";

/** Pseudo step id of the export page (not a pipeline step). */
export const EXPORT_ID = "export";

interface Props { steps: Step[]; current: string | null; onSelect: (id: string) => void }

export default function Sidebar({ steps, current, onSelect }: Props) {
  const blocks: { key: string; title: string; steps: Step[] }[] = [];
  for (const s of steps) {
    let b = blocks.find((x) => x.key === s.block);
    if (!b) blocks.push((b = { key: s.block, title: s.block_title, steps: [] }));
    b.steps.push(s);
  }
  return (
    <nav className="sidebar">
      {blocks.map((b) => (
        <div key={b.key} className="block">
          <h3>{b.title}</h3>
          {b.steps.map((s) => (
            <button key={s.id} className={s.id === current ? "step active" : "step"} onClick={() => onSelect(s.id)}
              title={statusText(s.status)}>
              <span className={`dot dot-${s.status.how ?? "none"}`} />
              <span className="mono">{s.id}</span> {s.title}
            </button>
          ))}
        </div>
      ))}
      <div className="block">
        <button className={current === EXPORT_ID ? "step active" : "step"} onClick={() => onSelect(EXPORT_ID)}>Xuất mẫu</button>
      </div>
    </nav>
  );
}
