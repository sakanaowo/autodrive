import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import type { NodeReport, PipelineNode } from "../api";
import { TermContextProvider, useTermText } from "../components/Term";
import { useT } from "../i18n";
import { nodeStatusKey } from "../panel/export_display";
import { CHECK_STEPS, PORTS } from "./layout";

export type StepNode = Node<{
  step: PipelineNode;
  report?: NodeReport;
  relation?: "input" | "consumer";
}, "step">;
export type IconKind = "api" | "human" | "export";

const iconPaths: Record<IconKind, string> = {
  api: "M3 8h12m-12 4h12M5 5l-1 10m8-10-1 10M2 1h14a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H2a1 1 0 0 1-1-1V2a1 1 0 0 1 1-1Z",
  human: "M12 5a3 3 0 1 1-6 0 3 3 0 0 1 6 0ZM3 16v-1a6 6 0 0 1 12 0v1",
  export: "m9 1 7 4v8l-7 4-7-4V5Zm0 16V9m7-4L9 9 2 5m3.5-2L13 7",
};

export function PipelineIcon({ kind }: { kind: IconKind }) {
  return (
    <svg className={`pipeline-icon pipeline-icon-${kind}`} viewBox="0 0 18 18" aria-hidden="true">
      <path d={iconPaths[kind]} />
    </svg>
  );
}

const sides = { left: Position.Left, right: Position.Right, top: Position.Top, bottom: Position.Bottom };

export function CardHandle({ port }: { port: keyof typeof PORTS }) {
  const { type, side, x, y } = PORTS[port];
  return (
    <Handle
      id={port}
      type={type}
      position={sides[side]}
      style={side === "left" || side === "right" ? { top: `${y * 100}%` } : { left: `${x * 100}%` }}
      isConnectable={false}
    />
  );
}

export default function NodeCard({ data: { step, report, relation } }: NodeProps<StepNode>) {
  const t = useT();
  const withTerms = useTermText();
  const name = t(`node.${step.id}.name`);
  const goal = t(`node.${step.id}.goal`);
  const isExport = step.kind === "export";
  const className = [
    "pipeline-card",
    isExport && "pipeline-card-export",
    CHECK_STEPS.has(step.id) && "pipeline-card-check",
    report && `pipeline-status-${report.status}`,
  ].filter(Boolean).join(" ");

  return (
    <TermContextProvider lane={step.lane}>
      <div className={className} data-relation={relation}>
        <div className="pipeline-card-meta">
          <span className="pipeline-card-id">{step.id}</span>
          {step.cost && <span title={t(`legend.${step.cost}`)}><PipelineIcon kind={step.cost} /></span>}
          {isExport && <span title={t("legend.export")}><PipelineIcon kind="export" /></span>}
          {report?.error && (
            <span className="pipeline-report-warning" role="img" aria-label={t("panel.result_unreadable")}
              title={t("panel.result_unreadable")} />
          )}
          {report && report.failed_checks > 0 && (
            <span className="pipeline-failed-checks" aria-label={t("legend.failed_checks", { count: report.failed_checks })}
              title={t("legend.failed_checks", { count: report.failed_checks })}>{report.failed_checks}</span>
          )}
        </div>
        <div className="pipeline-card-name" title={name}>{withTerms(name)}</div>
        <div className="pipeline-card-goal" title={goal}>{goal}</div>
        {report && <div className="pipeline-card-status">{t(nodeStatusKey(report.status, isExport))}</div>}
      </div>
      {(Object.keys(PORTS) as (keyof typeof PORTS)[]).map((port) => <CardHandle key={port} port={port} />)}
    </TermContextProvider>
  );
}
