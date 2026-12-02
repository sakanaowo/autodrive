import { fileUrl } from "../api";
import { LegendItems, MediaCaption } from "../components/ColorLegend";
import { useRunText } from "../hooks";
import { useT } from "../i18n";
import { findFile, useDataFormatting, type StepViewProps } from "./common";

type Kind = "text" | "image" | "past" | "future";
interface Row { from: number; to: number; count: number; kind: Kind; loss: boolean; content: string }

const KINDS: Record<string, Kind> = { text: "text", image: "image", "past trajectory": "past", "future trajectory": "future" };
const TONES: Record<Kind, string> = { text: "var(--tone-0)", image: "var(--tone-1)", past: "var(--tone-2)", future: "var(--tone-3)" };
// The legacy artifact uses a localized loss marker, so keep accepting it on disk.
const ROW = /^\s*(\d+)-(\d+)\s+(\d+)\s+(text|image|past trajectory|future trajectory)\s+(c\u00f3(?=\s|$))?\s*(.*)$/;

function parseTokens(text: string) {
  const lines = text.split("\n");
  const rows: Row[] = [];
  let last = -1;
  lines.forEach((line, index) => {
    const match = ROW.exec(line);
    if (!match) return;
    rows.push({
      from: Number(match[1]), to: Number(match[2]), count: Number(match[3]),
      kind: KINDS[match[4]], loss: Boolean(match[5]), content: match[6],
    });
    last = index;
  });
  return { rows, rest: last < 0 ? "" : lines.slice(last + 1).filter((line) => !line.startsWith("#")).join("\n").trim() };
}

const ROLE_COLORS = { system: "var(--tone-0)", user: "var(--tone-1)", assistant: "var(--tone-4)" };

function lineClass(line: string) {
  if (/^\s+image:/.test(line)) return "conv-image";
  if (/traj_(history|future)/.test(line)) return "conv-traj";
  if (line.startsWith("#")) return "muted";
  return "";
}

export default function ConversationView({ runId, files }: StepViewProps) {
  const t = useT();
  const format = useDataFormatting();
  const count = (value: number) => format(value, "count");
  const conv = findFile(files, /_conversation\.txt$/);
  const tok = findFile(files, /_tokens\.txt$/);
  const input = findFile(files, /_input\.png$/);
  const answer = findFile(files, /_answer\.png$/);
  const convText = useRunText(runId, conv?.path ?? null);
  const tokText = useRunText(runId, tok?.path ?? null);
  const parsed = tokText.data && parseTokens(tokText.data);
  const rows = parsed ? parsed.rows : [];
  const total = rows.reduce((sum, row) => sum + row.count, 0);
  const lossCount = rows.reduce((sum, row) => sum + (row.loss ? row.count : 0), 0);

  if (!conv && !tok && !input && !answer) return <p className="muted">{t("panel.no_result")}</p>;

  return (
    <section className="view">
      {conv && (
        <div>
          <h3>{t("data.conversation")}</h3>
          {convText.error && <p className="error">{t("data.conversation_read_error", { error: convText.error })}</p>}
          {convText.data && (
            <>
              <pre className="textfile conv">
                {convText.data.split("\n").map((line, index) => {
                  const role = /^\[(system|user|assistant)\]/.exec(line)?.[1];
                  return role
                    ? <span key={index} className={`conv-role conv-role-${role}`}>{t(`data.role.${role}`)}{line.slice(role.length + 2)}</span>
                    : <span key={index} className={lineClass(line)}>{line || " "}</span>;
                })}
              </pre>
              <div className="color-legend"><LegendItems items={[
                ...Object.entries(ROLE_COLORS).map(([role, color]) => ({ label: t(`data.role.${role}`), color })),
                { label: t("data.conversation_image"), color: "var(--tone-2)" },
                { label: t("data.conversation_trajectory"), color: "var(--tone-3)" },
              ]} /></div>
            </>
          )}
        </div>
      )}

      {tokText.error && <p className="error">{t("data.token_read_error", { error: tokText.error })}</p>}
      {parsed && (
        <>
          <figure className="data-media">
            <div className="segbar" role="img" aria-label={t("data.token_sequence")}>
              {rows.map((row) => (
                <span key={row.from} className={`seg seg-${row.kind}${row.loss ? " seg-loss" : ""}`} style={{ flexGrow: row.count }}
                  title={t("data.token_segment", {
                    from: count(row.from), to: count(row.to), kind: t(`data.token_kind.${row.kind}`), count: count(row.count),
                  }) + (row.loss ? ` · ${t("data.token_loss")}` : "")} />
              ))}
            </div>
            <MediaCaption items={[
              ...Object.entries(TONES).map(([kind, color]) => ({ label: t(`data.token_kind.${kind}`), color })),
              { label: t("data.token_loss_count", { count: count(lossCount), total: count(total) }), color: "var(--text)", mark: "outline" },
            ]} />
          </figure>
          <div className="data-table-scroll">
            <table className="grid segtable">
              <thead><tr>
                {["position", "count", "type", "loss", "content"].map((key) => <th key={key}>{t(`data.token_${key}`)}</th>)}
              </tr></thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.from} className={`row-${row.kind}${row.loss ? " row-loss" : ""}`}>
                    <td className="mono">{count(row.from)}–{count(row.to)}</td>
                    <td className="mono">{count(row.count)}</td>
                    <td>{t(`data.token_kind.${row.kind}`)}</td>
                    <td>{row.loss ? t("data.yes") : ""}</td>
                    <td className="mono clip" title={row.content}>{row.content}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {parsed.rest && <pre className="textfile">{parsed.rest}</pre>}
        </>
      )}

      {(input || answer) && (
        <div className="media-pair">
          {input && <figure className="plain">
            <h3>{t("data.model_input")}</h3>
            <img src={fileUrl(runId, input.path)} alt={t("data.model_input")} />
            <MediaCaption items={[{ label: t("data.camera_color") }]} />
          </figure>}
          {answer && <figure className="plain">
            <h3>{t("data.model_answer")}</h3>
            <img src={fileUrl(runId, answer.path)} alt={t("data.model_answer")} />
            <MediaCaption items={[
              { label: t("data.sample_past"), color: "#1f77b4" },
              { label: t("data.trajectory_future"), color: "#ff7f0e" },
              { label: t("data.trajectory_decoded"), color: "#2ca02c", mark: "dashed" },
            ]} />
          </figure>}
        </div>
      )}
    </section>
  );
}
