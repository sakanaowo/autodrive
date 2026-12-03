import type { ExportEntry, NodeReport } from "../api";
import { useT } from "../i18n";
import { MetricCards } from "./OverviewTab";
import { exportFolder, exportTimestamp, shortFolderName } from "./export_display";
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

export function ExportOverview({ entries, error, nodeId, runId, report, reportLoading }: Props & {
  nodeId: string; runId: string; report?: NodeReport; reportLoading?: boolean;
}) {
  const t = useT();
  const { formatValue } = useReportFormatting();
  const notice = useHistoryNotice({ entries, error });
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
                {["when", "samples", "size", "folder"].map((key) => (
                  <th key={key} scope="col">{t(`data.export.${key}`)}</th>
                ))}
              </tr></thead>
              <tbody>{entries?.map((entry) => {
                const folder = exportFolder(entry.path);
                const name = shortFolderName(folder);
                return (
                  <tr key={entry.path}>
                    <td className="numeric"><time dateTime={entry.created}>{exportTimestamp(entry.created)}</time></td>
                    <td className="numeric">{formatValue(entry.samples, "count")}</td>
                    <td className="numeric">{formatValue(entry.size_mb ?? "", "mb")}</td>
                    <td title={folder}>{name === runId ? t("folder.run_default") : name}
                      {entry.missing && <span className="export-missing">{t("data.export.missing")}</span>}
                    </td>
                  </tr>
                );
              })}</tbody>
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
              {entries?.map(({ path }) => <li key={path}><code>{path}</code></li>)}
            </ul>
          )}
          <p className="muted">{t("data.export.read")} <code>Phase1Collator</code> · <code>docs/training_handoff.md</code></p>
        </div>
      </details>
    </div>
  );
}
