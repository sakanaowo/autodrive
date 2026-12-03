import type { NodeReport, ReportMetric } from "../api";
import { useTermText } from "../components/Term";
import { useT } from "../i18n";
import { PanelSource } from "./DefinitionPanel";
import ReportError from "./ReportError";
import { useReportFormatting } from "./reportFormatting";

export function MetricCards({ nodeId, metrics, originalCallDate }: {
  nodeId: string; metrics: ReportMetric[]; originalCallDate?: string;
}) {
  const t = useT();
  const { formatValue } = useReportFormatting();
  const withTerms = useTermText();
  if (!metrics.length) return null;
  const [, month, day] = originalCallDate?.split("-") ?? [];

  return (
    <dl className="metric-cards">
      {metrics.map(({ key, value, unit }, index) => (
        <div className="metric-card" key={`${key}:${index}`}>
          <dt>{withTerms(day && month && key === "cost_usd"
            ? t("metric.original_call_cost", { date: `${day}/${month}` })
            : t(`metric.${nodeId}.${key}`))}</dt>
          <dd>{formatValue(value, nodeId === "P2.3" && unit === "ratio" ? "score" : unit)}</dd>
        </div>
      ))}
    </dl>
  );
}

export default function OverviewTab({ nodeId, report }: { nodeId: string; report?: NodeReport }) {
  const t = useT();
  const { formatValue, formatThreshold } = useReportFormatting();
  const withTerms = useTermText();

  if (report?.error) return <ReportError error={report.error} />;
  if (!report?.available) return <p className="muted">{t("panel.no_result")}</p>;

  return (
    <div className="node-overview">
      <MetricCards nodeId={nodeId} metrics={report.metrics} originalCallDate={report.original_call_date} />
      {report.checks.length > 0 && (
        <div className="check-table-frame">
          <table className="check-table">
            <thead>
              <tr>
                <th scope="col">{t("panel.check")}</th>
                <th scope="col">{t("panel.threshold")}</th>
                <th scope="col">{t("panel.result")}</th>
                <th scope="col">{t("panel.verdict")}</th>
              </tr>
            </thead>
            <tbody>
              {report.checks.map((check) => (
                <tr key={check.key}>
                  <th scope="row">{withTerms(t(`check.${nodeId}.${check.key}`))}</th>
                  <td>{formatThreshold(check)}</td>
                  <td className="numeric">{formatValue(check.value, check.unit)}</td>
                  <td>
                    <span className={check.passed ? "check-passed" : "check-failed"}>
                      {t(check.passed ? "panel.passed" : "panel.failed")}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <PanelSource nodeId={nodeId} />
    </div>
  );
}
