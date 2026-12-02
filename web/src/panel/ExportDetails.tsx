import { useEffect, useState } from "react";
import type { ExportEntry, NodeReport } from "../api";
import { useT } from "../i18n";
import { MetricCards } from "./OverviewTab";
import { exportTimestamp } from "./export_display";
import { useReportFormatting } from "./reportFormatting";

interface Props {
  entries: ExportEntry[] | null;
  error: string | null;
}

function useHistoryNotice({ entries, error }: Props) {
  const t = useT();
  if (error) return t("data.export.history_error");
  if (!entries) return t("panel.loading");
  if (!entries.length) return t("data.export.empty");
}

export function ExportOverview({ entries, error, nodeId, report, reportLoading }: Props & {
  nodeId: string; report?: NodeReport; reportLoading?: boolean;
}) {
  const t = useT();
  const { formatValue } = useReportFormatting();
  const notice = useHistoryNotice({ entries, error });
  const [copyFeedback, setCopyFeedback] = useState<{ name: string; ok: boolean }>();
  useEffect(() => {
    if (!copyFeedback) return;
    const timer = window.setTimeout(() => setCopyFeedback(undefined), 1800);
    return () => window.clearTimeout(timer);
  }, [copyFeedback]);

  async function copy(entry: ExportEntry) {
    try {
      await navigator.clipboard.writeText(entry.path);
      setCopyFeedback({ name: entry.name, ok: true });
    } catch {
      setCopyFeedback({ name: entry.name, ok: false });
    }
  }

  return (
    <div className="node-overview export-overview">
      {report?.error ? <p className="muted">{t("panel.result_unreadable")}</p>
        : reportLoading ? <p className="muted">{t("panel.loading")}</p>
        : report && <MetricCards nodeId={nodeId} metrics={report.metrics.filter(({ key }) => key !== "exports")} />}
      <section className="export-history">
        <h3>{t("data.export.history")}</h3>
        {notice ? <p className={error ? "error" : "muted"}>{notice}</p> : (
          <div className="check-table-frame export-history-frame">
            <table className="check-table">
              <thead><tr>
                {["when", "scope", "samples", "size", "pack"].map((key) => (
                  <th key={key} scope="col">{t(`data.export.${key}`)}</th>
                ))}
              </tr></thead>
              <tbody>{entries?.map((entry) => (
                <tr key={entry.name}>
                  <td className="numeric"><time dateTime={entry.created}>{exportTimestamp(entry.created)}</time></td>
                  <td>{entry.scope ? t(`data.export.scope_${entry.scope}`, { count: formatValue(entry.samples, "count") }) : "—"}</td>
                  <td className="numeric">{formatValue(entry.samples, "count")}</td>
                  <td className="numeric">{formatValue(entry.size_mb, "mb")}</td>
                  <td><div className="export-package">
                    <code>{entry.name}</code>
                    <button type="button" className="export-copy" aria-label={t("data.export.copy")}
                      title={t("data.export.copy")} onClick={() => void copy(entry)}>
                      <svg viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.4">
                        <rect x="5.5" y="5.5" width="8" height="8" rx="1.3" />
                        <path d="M3.5 10.5h-.3a.7.7 0 0 1-.7-.7V3.2c0-.4.3-.7.7-.7h6.6c.4 0 .7.3.7.7v.3" />
                      </svg>
                    </button>
                    <span className="export-copy-status" role="status">
                      {copyFeedback?.name === entry.name && t(copyFeedback.ok ? "data.export.copied" : "data.export.copy_error")}
                    </span>
                  </div></td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

export function ExportTechnical({ entries, error }: Props) {
  const t = useT();
  const notice = useHistoryNotice({ entries, error });
  return (
    <div className="technical-tab">
      <details>
        <summary>{t("data.export.paths")}</summary>
        <div className="technical-section-body export-paths">
          {notice ? <p className={error ? "error" : "muted"}>{notice}</p> : (
            <ul className="artifact-list">
              {entries?.map(({ name, path }) => <li key={name}><code>{path}</code></li>)}
            </ul>
          )}
          <p className="muted">{t("data.export.read")} <code>Phase1Collator</code> · <code>docs/training_handoff.md</code></p>
        </div>
      </details>
    </div>
  );
}
