import { useEffect, useState } from "react";
import { getFiles, type FileInfo } from "../api";
import { useRunText } from "../hooks";
import { useT } from "../i18n";
import { useDataFormatting } from "./common";
import { inspectionSamples, parseTokens } from "./conversation_data";

function RawSample({ runId, sample }: { runId: string; sample: ReturnType<typeof inspectionSamples>[number] }) {
  const t = useT();
  const format = useDataFormatting();
  const count = (value: number) => format(value, "count");
  const conv = useRunText(runId, sample.conversation ?? null);
  const tokens = useRunText(runId, sample.tokens ?? null);
  const parsed = tokens.data && parseTokens(tokens.data);
  return (
    <div className="raw-inspection">
      <h3>{sample.clipLabel} {sample.time !== undefined && format(sample.time, "s")}</h3>
      {conv.error && <p className="error">{t("data.conversation_read_error", { error: conv.error })}</p>}
      {conv.data && <pre className="textfile">{conv.data}</pre>}
      {tokens.error && <p className="error">{t("data.token_read_error", { error: tokens.error })}</p>}
      {parsed && (parsed.rows.length ? (
        <>
          <div className="data-table-scroll">
            <table className="grid segtable">
              <thead><tr>
                {["position", "count", "type", "loss", "content"].map((key) => <th key={key}>{t(`data.token_${key}`)}</th>)}
              </tr></thead>
              <tbody>
                {parsed.rows.map((row) => (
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
      ) : <pre className="textfile">{tokens.data}</pre>)}
    </div>
  );
}

export default function RawConversation({ runId, revision }: { runId: string; revision?: number }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [files, setFiles] = useState<FileInfo[] | "failed">();
  useEffect(() => {
    if (!open) return;
    let live = true;
    getFiles(runId, "P1.2")
      .then((files) => { if (live) setFiles(files); })
      .catch(() => { if (live) setFiles("failed"); });
    return () => { live = false; };
  }, [runId, open, revision]);
  const samples = Array.isArray(files)
    ? inspectionSamples(files.map(({ path }) => path)).filter(({ conversation, tokens }) => conversation || tokens) : [];

  return (
    <details onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>{t("technical.raw_conversation")}</summary>
      {open && <div className="technical-section-body">
        {samples.length ? samples.map((sample) => <RawSample key={sample.stem} runId={runId} sample={sample} />)
          : <p className={files === "failed" ? "error" : "muted"}>
            {t(files === "failed" ? "technical.files_error" : files ? "panel.no_result" : "panel.loading")}
          </p>}
      </div>}
    </details>
  );
}
