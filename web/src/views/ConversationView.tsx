import { fileUrl } from "../api";
import { useRunText } from "../hooks";
import { findFile, type StepViewProps } from "./common";

type Kind = "text" | "image" | "past" | "future";
interface Row { from: number; to: number; count: number; kind: Kind; loss: boolean; content: string }

const KIND: Record<string, Kind> = { text: "text", image: "image", "past trajectory": "past", "future trajectory": "future" };
const KIND_TEXT: Record<Kind, string> = { text: "chữ", image: "token ảnh", past: "quỹ đạo quá khứ", future: "quỹ đạo tương lai" };
const ROW = /^\s*(\d+)-(\d+)\s+(\d+)\s+(text|image|past trajectory|future trajectory)\s+(có(?=\s|$))?\s*(.*)$/;

/** Parse the table of `*_tokens.txt`: header line, one row per segment, then the raw token lists. */
function parseTokens(text: string) {
  const lines = text.split("\n");
  const rows: Row[] = [];
  let last = -1;
  lines.forEach((l, i) => {
    const m = ROW.exec(l);
    if (!m) return;
    rows.push({ from: +m[1], to: +m[2], count: +m[3], kind: KIND[m[4]], loss: !!m[5], content: m[6] });
    last = i;
  });
  return { title: lines[0].replace(/^#\s*/, ""), rows, rest: last >= 0 ? lines.slice(last + 1).join("\n").trim() : "" };
}

function lineClass(l: string): string {
  if (/^\[(system|user|assistant)\]/.test(l)) return "conv-role";
  if (/^\s+image:/.test(l)) return "conv-image";
  if (/traj_(history|future)/.test(l)) return "conv-traj";
  if (l.startsWith("#")) return "muted";
  return "";
}

/** P1.2: the sample as the model receives it. */
export default function ConversationView({ runId, files }: StepViewProps) {
  const conv = findFile(files, /_conversation\.txt$/);
  const tok = findFile(files, /_tokens\.txt$/);
  const input = findFile(files, /_input\.png$/);
  const answer = findFile(files, /_answer\.png$/);
  const convText = useRunText(runId, conv?.path ?? null);
  const tokText = useRunText(runId, tok?.path ?? null);
  const parsed = tokText.data ? parseTokens(tokText.data) : null;
  const total = parsed ? parsed.rows.reduce((s, r) => s + r.count, 0) : 0;
  const lossCount = parsed ? parsed.rows.filter((r) => r.loss).reduce((s, r) => s + r.count, 0) : 0;

  return (
    <section className="view">
      <h2 className="first">Chuỗi token</h2>
      {tokText.error && <p className="error">Không đọc được file token: {tokText.error}</p>}
      {parsed && (
        <>
          <p>{parsed.title}</p>
          <div className="segbar" role="img" aria-label="Các đoạn của chuỗi token theo độ dài">
            {parsed.rows.map((r, i) => (
              <span key={i} className={`seg seg-${r.kind}${r.loss ? " seg-loss" : ""}`} style={{ flexGrow: r.count }}
                title={`${r.from}-${r.to}: ${KIND_TEXT[r.kind]}, ${r.count} token${r.loss ? ", tính loss" : ""}`} />
            ))}
          </div>
          <p className="muted legend">
            {(Object.keys(KIND_TEXT) as Kind[]).map((k) => <span key={k}><span className={`sw seg-${k}`} /> {KIND_TEXT[k]} </span>)}
            <span><span className="sw seg-future seg-loss" /> viền đậm: vị trí tính loss ({lossCount}/{total})</span>
          </p>
          <table className="grid segtable">
            <thead><tr><th>Vị trí</th><th>Số token</th><th>Loại</th><th>Loss</th><th>Nội dung</th></tr></thead>
            <tbody>
              {parsed.rows.map((r, i) => (
                <tr key={i} className={`row-${r.kind}${r.loss ? " row-loss" : ""}`}>
                  <td className="mono">{r.from}-{r.to}</td>
                  <td className="mono">{r.count}</td>
                  <td>{KIND_TEXT[r.kind]}</td>
                  <td>{r.loss ? "có" : ""}</td>
                  <td className="mono clip">{r.content}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {parsed.rest && <pre className="textfile">{parsed.rest}</pre>}
        </>
      )}

      <div className="media-pair">
        <div>
          <h2>Đầu vào của model</h2>
          {input && <figure className="plain"><img src={fileUrl(runId, input.path)} alt="Ảnh đầu vào của mẫu" /></figure>}
        </div>
        <div>
          <h2>Đáp án (token cần dự đoán)</h2>
          {answer && <figure className="plain"><img src={fileUrl(runId, answer.path)} alt="Ảnh đáp án của mẫu" /></figure>}
        </div>
      </div>

      <h2>Hội thoại</h2>
      {convText.error && <p className="error">Không đọc được file hội thoại: {convText.error}</p>}
      {convText.data && (
        <pre className="textfile conv">
          {convText.data.split("\n").map((l, i) => <div key={i} className={lineClass(l)}>{l || " "}</div>)}
        </pre>
      )}
    </section>
  );
}
