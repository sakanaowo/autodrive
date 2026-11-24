// "Thuộc tính tại con trỏ": one row of each file at time t, column by column (name, value, unit, meaning).
import { useEffect, useState } from "react";
import { api, type FieldSection, type Fields } from "../api";

/** Fields at t, refetched when the cursor stops moving. */
export function useFields(clip: string, t: number): Fields | null {
  const [data, setData] = useState<Fields | null>(null);
  useEffect(() => {
    let alive = true;
    const timer = setTimeout(() => {
      api
        .fields(clip, t)
        .then((d) => alive && setData(d))
        .catch(() => alive && setData(null));
    }, 150);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [clip, t]);
  return data;
}

function fmt(v: FieldSection["rows"][number]["value"]): string {
  if (v === null) return "–";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : String(Math.round(v * 1e4) / 1e4);
  return String(v);
}

type TableProps = { sec: FieldSection; open?: boolean; mark?: string[] };

/** One file: collapsible, rows scroll inside a fixed height so a 47-column CSV stays compact. */
export function FieldTable({ sec, open = true, mark }: TableProps) {
  return (
    <details className="ftab" open={open}>
      <summary>
        <code>{sec.title}</code>
        {sec.note && <span>{sec.note}</span>}
      </summary>
      {sec.rows.length === 0 ? (
        <p className="muted small">không có dòng nào</p>
      ) : (
        <div className="ftab-body">
          <table>
            <tbody>
              {sec.rows.map((r) => {
                const cls = [r.name.startsWith("(tính)") && "derived", mark?.includes(r.name) && "mark"].filter(Boolean).join(" ");
                return (
                  <tr key={r.name} className={cls || undefined} title={r.desc || undefined}>
                    <th scope="row">{r.name}</th>
                    <td className="fv">
                      {fmt(r.value)}
                      {r.unit && <span className="fu"> {r.unit}</span>}
                    </td>
                    <td className="fd">{r.desc}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </details>
  );
}

type Props = { fields: Fields | null; keys: string[]; closed?: string[] };

export function FieldsView({ fields, keys, closed = [] }: Props) {
  if (!fields) return <p className="muted small">Đang đọc thuộc tính...</p>;
  return (
    <div className="fields">
      {keys
        .filter((k) => fields.sections[k])
        .map((k) => (
          <FieldTable key={k} sec={fields.sections[k]} open={!closed.includes(k)} />
        ))}
    </div>
  );
}
