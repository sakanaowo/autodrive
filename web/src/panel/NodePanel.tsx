import { useId, useState, type ReactNode } from "react";
import { startJob, type Job, type NodeReport, type PipelineNode } from "../api";
import ApiConfirm from "../components/ApiConfirm";
import { TermContextProvider, useTermText } from "../components/Term";
import { useT } from "../i18n";
import DataTab from "./DataTab";
import DefinitionPanel from "./DefinitionPanel";
import OverviewTab from "./OverviewTab";
import TechnicalTab from "./TechnicalTab";

const panelTabs = ["overview", "data", "technical"] as const;
type PanelTab = typeof panelTabs[number];

interface Props {
  nodeId: string;
  runId?: string;
  node?: PipelineNode;
  report?: NodeReport;
  reportLoading?: boolean;
  apiHasOutput: boolean;
  busy: boolean;
  activeJobId?: string;
  dataRevision?: number;
  clips?: string[];
  clip?: string | null;
  tab?: PanelTab;
  onSelectTab?: (tab: PanelTab) => void;
  onSelectClip?: (clip: string) => void;
  onDataSaved?: () => void;
  onClose?: () => void;
  onNewRun: () => void;
  onJobStarted: (job: Job) => void;
}

export default function NodePanel({
  nodeId, runId, node, report, reportLoading, apiHasOutput, busy, activeJobId, dataRevision,
  clips = [], clip, tab, onSelectTab, onSelectClip, onDataSaved, onClose, onNewRun, onJobStarted,
}: Props) {
  const t = useT();
  const withTerms = useTermText();
  const titleId = useId();
  const contentId = useId();
  const [localTab, setLocalTab] = useState<PanelTab>("overview");
  const [starting, setStarting] = useState(false);
  const [jobError, setJobError] = useState<string>();
  const selectedTab = tab ?? localTab;
  const selectTab = onSelectTab ?? setLocalTab;
  const status = report?.status;
  const isApi = node?.cost === "api";
  const isExport = nodeId === "E1" || nodeId === "E2";
  const hasOutput = report?.has_output ?? (status === "run" || status === "reuse");
  const disabledReason = starting ? t("job.starting")
    : busy || status === "running" ? t("job.busy")
    : reportLoading ? t("panel.loading")
    : !report ? t("panel.status_unavailable")
    : status === "n_a" ? t("job.not_applicable") : undefined;

  async function runStep() {
    if (!runId || disabledReason) return;
    if (hasOutput && !window.confirm(t("job.confirm_overwrite", { step: nodeId }))) return;
    setStarting(true);
    setJobError(undefined);
    try {
      onJobStarted(await startJob(runId, [nodeId.toLowerCase()], hasOutput));
    } catch (error) {
      setJobError((error as Error).message);
    } finally {
      setStarting(false);
    }
  }

  const action = nodeId === "raw" ? "new_run" : isExport ? "export"
    : hasOutput || nodeId === "T3e" ? "rerun" : nodeId === "P2.4" ? "create_review" : "run";
  const actionReason = nodeId === "raw" || isExport ? undefined : disabledReason;
  const handleAction = nodeId === "raw" ? onNewRun : isExport ? () => selectTab("data") : runStep;

  const panel = (apiAction?: ReactNode, apiDetails?: ReactNode) => (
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
          {runId && (apiAction ?? (
            <button className="node-action" type="button" disabled={!!actionReason} title={actionReason} onClick={handleAction}>
              {t(`action.${action}`)}
            </button>
          ))}
          {onClose && (
            <button className="node-panel-close plain" type="button" aria-label={t("panel.close")} onClick={onClose}>
              <span aria-hidden="true">×</span>
            </button>
          )}
        </header>
        {runId ? (
          <>
            {jobError && <p className="node-action-error error" role="alert">{t("job.start_error", { error: jobError })}</p>}
            {apiDetails}
            <div className="node-tabs" role="group" aria-label={t("panel.tabs")}>
              {panelTabs.map((id) => (
                <button
                  aria-controls={contentId}
                  aria-pressed={selectedTab === id}
                  data-tab={id}
                  key={id}
                  type="button"
                  onClick={() => selectTab(id)}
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
                  status={status}
                  activeJobId={activeJobId}
                  dataRevision={dataRevision}
                />
              ) : selectedTab === "data" ? (
                <DataTab
                  runId={runId} nodeId={nodeId} clips={clips} clip={clip}
                  report={report} reportLoading={reportLoading} dataRevision={dataRevision} busy={busy}
                  onSelectClip={onSelectClip} onSaved={onDataSaved}
                  onRun={nodeId === "T3e" ? runStep : undefined} runDisabledReason={disabledReason}
                />
              ) : reportLoading ? <p className="muted">{t("panel.loading")}</p> : (
                <OverviewTab nodeId={nodeId} report={report} />
              )}
            </div>
          </>
        ) : <DefinitionPanel nodeId={nodeId} checks={node?.checks} metrics={node?.metrics} />}
      </aside>
    </TermContextProvider>
  );
  return runId && isApi ? (
    <ApiConfirm runId={runId} hasOutput={apiHasOutput} dataRevision={dataRevision} disabledReason={disabledReason}
      onStarted={onJobStarted}>
      {panel}
    </ApiConfirm>
  ) : panel();
}
