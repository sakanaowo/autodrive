import { useMemo } from "react";
import type { CheckDefinition, ReportUnit } from "../api";
import { useLanguage, useT } from "../i18n";
import { formatStorageSize } from "./export_display";

const operators: Record<string, string> = { "==": "=", "<=": "≤", ">=": "≥" };

export function useReportFormatting() {
  const t = useT();
  const { lang } = useLanguage();
  const formatters = useMemo(() => ({
    number: new Intl.NumberFormat(lang, { maximumFractionDigits: 2 }),
    count: new Intl.NumberFormat(lang, { maximumFractionDigits: 0 }),
    ratio: new Intl.NumberFormat(lang, { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 }),
    fixed: new Intl.NumberFormat(lang, { minimumFractionDigits: 2, maximumFractionDigits: 2 }),
  }), [lang]);

  function formatValue(value: number | string, unit: ReportUnit | "ms" | "mps" | "deg" | "score") {
    if (typeof value === "string") return value || "—";
    if (unit === "mb") {
      const size = formatStorageSize(value, lang);
      return t(`unit.${size.unit}`, { value: size.value });
    }
    if (unit === "count" || unit === "ratio") return formatters[unit].format(value);
    if (unit === "score") return formatters.fixed.format(value);
    const formatted = (unit === "usd" ? formatters.fixed : formatters.number).format(value);
    return unit === "" ? formatted : t(`unit.${unit}`, { value: formatted });
  }

  function formatParam(key: string, value: unknown) {
    const formatted = typeof value === "number" ? formatValue(value, "")
      : typeof value === "string" ? value : JSON.stringify(value);
    const translation = `param.${key}`;
    const label = t(translation, { value: formatted });
    return label === translation ? `${key} ${formatted}` : label;
  }

  function formatThreshold(check: CheckDefinition) {
    const operator = Object.hasOwn(operators, check.op) ? operators[check.op] : check.op;
    return (
      <>
        <span className="numeric">{operator} {formatValue(check.threshold, check.unit)}</span>
        {Object.entries(check.params).map(([key, value]) => (
          <span className="check-parameter" key={key}>{formatParam(key, value)}</span>
        ))}
      </>
    );
  }

  return { formatThreshold, formatValue };
}
