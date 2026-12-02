import { Handle, type Node, type NodeProps } from "@xyflow/react";
import type { NodeReport, PipelineNode } from "../api";
import Term, { TermContextProvider } from "../components/Term";
import { useT } from "../i18n";
import { PORTS } from "./layout";

export type StepNode = Node<{ step: PipelineNode; report?: NodeReport }, "step">;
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

const cardTerms = ["t0", "meta_action", "ego", "calibration", "keyframe", "coc", "vlm"] as const;

export default function NodeCard({ data: { step, report } }: NodeProps<StepNode>) {
  const t = useT();
  const terms = new Map(cardTerms.map((id) => [t(`term.${id}`), id]));
  const pattern = new RegExp(`(${[...terms.keys()].join("|")})`, "g");
  const withTerms = (text: string) => text.split(pattern).map((part, index) => {
    const id = terms.get(part);
    return id ? <Term key={index} id={id} /> : part;
  });
  const isExport = step.kind === "export";
  const className = [
    "pipeline-card",
    isExport && "pipeline-card-export",
    report && `pipeline-status-${report.status}`,
  ].filter(Boolean).join(" ");

  return (
    <TermContextProvider lane={step.lane}>
      <div className={className}>
        <div className="pipeline-card-meta">
          <span className="pipeline-card-id">{step.id}</span>
          {step.cost && <span title={t(`legend.${step.cost}`)}><PipelineIcon kind={step.cost} /></span>}
          {isExport && <span title={t("legend.export")}><PipelineIcon kind="export" /></span>}
          {report && report.failed_checks > 0 && (
            <span className="pipeline-failed-checks" aria-label={t("legend.failed_checks", { count: report.failed_checks })}
              title={t("legend.failed_checks", { count: report.failed_checks })}>{report.failed_checks}</span>
          )}
        </div>
        <div className="pipeline-card-name">{withTerms(t(`node.${step.id}.name`))}</div>
        <div className="pipeline-card-goal">
          {withTerms(t(`node.${step.id}.goal`))}
          {step.id === "P2.1" && <> (<Term id="t0" />)</>}
        </div>
        {report && <div className="pipeline-card-status">{t(`status.${report.status}`)}</div>}
      </div>
      {PORTS.map(({ type, position }) => (
        <Handle key={`${type}-${position}`} id={position} type={type} position={position} isConnectable={false} />
      ))}
    </TermContextProvider>
  );
}
