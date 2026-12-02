import { useId, useState } from "react";
import type { NodeReport, PipelineNode } from "../api";
import { TermContextProvider, useTermText } from "../components/Term";
import { useT } from "../i18n";
import DataTab from "./DataTab";
import DefinitionPanel from "./DefinitionPanel";
import OverviewTab from "./OverviewTab";
import TechnicalTab from "./TechnicalTab";

const panelTabs = ["overview", "data", "technical"] as const;
type PanelTab = typeof panelTabs[number];
export type PanelAction = "run" | "rerun" | "estimate" | "export" | "new_run";

interface Props {
  nodeId: string;
  runId?: string;
  node?: PipelineNode;
  report?: NodeReport;
  reportLoading?: boolean;
  clips?: string[];
  clip?: string | null;
  tab?: PanelTab;
  onSelectTab?: (tab: PanelTab) => void;
  onSelectClip?: (clip: string) => void;
  onDataSaved?: () => void;
  onClose?: () => void;
  onAction?: (action: PanelAction) => void;
}

function primaryAction(nodeId: string, status?: NodeReport["status"]): PanelAction {
  if (nodeId === "raw") return "new_run";
  if (nodeId === "E1" || nodeId === "E2") return "export";
  if (nodeId === "P2.2" || nodeId === "P2.3") return "estimate";
  if (nodeId === "T3e" || status === "run" || status === "reuse") return "rerun";
  return "run";
}

export default function NodePanel({
  nodeId, runId, node, report, reportLoading, clips = [], clip, tab, onSelectTab, onSelectClip, onDataSaved, onClose, onAction,
}: Props) {
  const t = useT();
  const withTerms = useTermText();
  const titleId = useId();
  const contentId = useId();
  const [localTab, setLocalTab] = useState<PanelTab>("overview");
  const selectedTab = tab ?? localTab;
  const action = primaryAction(nodeId, report?.status);
  const status = report?.status;

  return (
    <TermContextProvider lane={node?.lane}>
      <aside className="node-panel" aria-labelledby={titleId}>
        <header className="node-panel-header">
          <div className="node-panel-heading">
            <div className="node-panel-meta">
              <span className="mono">{nodeId}</span>
              {runId && (
                <span className={`node-status${status ? ` pipeline-status-${status}` : ""}`}>
                  {t(status ? `status.${status}` : reportLoading ? "panel.loading" : "panel.status_unavailable")}
                </span>
              )}
            </div>
            <h2 id={titleId}>{withTerms(t(`node.${nodeId}.name`))}</h2>
          </div>
          {runId && <button className="node-action" type="button" disabled={!onAction} onClick={() => onAction?.(action)}>
            {t(`action.${action}`)}
          </button>}
          {onClose && (
            <button className="node-panel-close plain" type="button" aria-label={t("panel.close")} onClick={onClose}>
              <span aria-hidden="true">×</span>
            </button>
          )}
        </header>
        {runId ? (
          <>
            <div className="node-tabs" role="group" aria-label={t("panel.tabs")}>
              {panelTabs.map((id) => (
                <button
                  aria-controls={contentId}
                  aria-pressed={selectedTab === id}
                  data-tab={id}
                  key={id}
                  type="button"
                  onClick={() => (onSelectTab ?? setLocalTab)(id)}
                >
                  {t(`tab.${id}`)}
                </button>
              ))}
            </div>
            <div className="node-tab-content" id={contentId}>
              {selectedTab === "technical" ? (
                <TechnicalTab
                  runId={runId}
                  nodeId={nodeId}
                  hasStepFiles={node ? node.kind === "step" : nodeId !== "raw" && nodeId !== "E1" && nodeId !== "E2"}
                  perClip={node?.per_clip ?? false}
                  clips={clips}
                  clip={clip}
                  onSelectClip={onSelectClip}
                />
              ) : selectedTab === "data" ? (
                <DataTab runId={runId} nodeId={nodeId} clips={clips} clip={clip} onSelectClip={onSelectClip} onSaved={onDataSaved} />
              ) : reportLoading ? <p className="muted">{t("panel.loading")}</p> : (
                <OverviewTab nodeId={nodeId} report={report} />
              )}
            </div>
          </>
        ) : <DefinitionPanel nodeId={nodeId} checks={node?.checks} metrics={node?.metrics} />}
      </aside>
    </TermContextProvider>
  );
}
