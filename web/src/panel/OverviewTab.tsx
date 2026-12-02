import type { NodeReport, ReportCheck, ReportUnit } from "../api";
import { useTermText } from "../components/Term";
import { useLanguage, useT } from "../i18n";
import { PanelSource } from "./DefinitionPanel";

const operators = { "==": "=", "<=": "≤", ">=": "≥" };
const parameterUnits: Record<string, string> = {
  pos_std_max_m: "m",
  heading_std_max_deg: "°",
  speed_diff_max_mps: "m/s",
  speed_mismatch_min_s: "s",
  camera_gap_factor: "×",
};

export default function OverviewTab({ nodeId, report }: { nodeId: string; report?: NodeReport }) {
  const t = useT();
  const { lang } = useLanguage();
  const withTerms = useTermText();

  if (!report?.available) return <p className="muted">{t("panel.no_result")}</p>;

  const number = new Intl.NumberFormat(lang, { maximumFractionDigits: 6 });
  const percent = new Intl.NumberFormat(lang, { style: "percent", maximumFractionDigits: 2 });

  function formatValue(value: number | string, unit: ReportUnit) {
    if (typeof value === "string") return value || "—";
    if (unit === "ratio") return percent.format(value);
    const formatted = number.format(value);
    if (unit === "" || unit === "count") return formatted;
    return t(`unit.${unit}`, { value: formatted });
  }

  function formatParam(key: string, value: unknown) {
    const translation = `param.${key}`;
    const label = t(translation);
    const unit = parameterUnits[key];
    const parameter = typeof value === "number"
      ? `${number.format(value)}${unit ? (unit === "°" || unit === "×" ? unit : ` ${unit}`) : ""}`
      : typeof value === "string" ? value : JSON.stringify(value);
    return `${label === translation ? key : label} ${parameter}`;
  }

  function threshold(check: ReportCheck) {
    return (
      <>
        <span className="numeric">{operators[check.op]} {formatValue(check.threshold, check.unit)}</span>
        {Object.entries(check.params).map(([key, value]) => (
          <span className="check-parameter" key={key}>{formatParam(key, value)}</span>
        ))}
      </>
    );
  }

  return (
    <div className="node-overview">
      {report.metrics.length > 0 && (
        <dl className="metric-cards">
          {report.metrics.map(({ key, value, unit }, index) => (
            <div className="metric-card" key={`${key}:${index}`}>
              <dt>{withTerms(t(`metric.${nodeId}.${key}`))}</dt>
              <dd>{formatValue(value, unit)}</dd>
            </div>
          ))}
        </dl>
      )}
      {report.checks.length > 0 && (
        <div className="check-table-scroll">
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
                  <td>{threshold(check)}</td>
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
