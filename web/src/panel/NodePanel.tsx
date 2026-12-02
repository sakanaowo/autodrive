import { useEffect, useId, useState, type ReactNode } from "react";
import { startJob, type Job, type NodeReport, type PipelineNode } from "../api";
import ApiConfirm from "../components/ApiConfirm";
import ConfirmDialog from "../components/ConfirmDialog";
import ExportDialog from "../components/ExportDialog";
import { TermContextProvider, useTermText } from "../components/Term";
import { useExports } from "../hooks";
import { useLanguage, useT } from "../i18n";
import DataTab from "./DataTab";
import DefinitionPanel, { NodePurpose } from "./DefinitionPanel";
import { ExportOverview, ExportTechnical } from "./ExportDetails";
import { nodeStatusKey, panelTabs, panelTab, type PanelTab } from "./export_display";
import OverviewTab from "./OverviewTab";
import TechnicalTab from "./TechnicalTab";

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
  itemKey?: string | null;
  tab?: PanelTab;
  onSelectTab?: (tab: PanelTab) => void;
  onSelectClip?: (clip: string) => void;
  onSelectItem?: (key: string, replace?: boolean) => void;
  onDataSaved?: () => void;
  onClose?: () => void;
  onJobStarted: (job: Job) => void;
}

export default function NodePanel({
  nodeId, runId, node, report, reportLoading, apiHasOutput, busy, activeJobId, dataRevision,
  clips = [], clip, itemKey, tab, onSelectTab, onSelectClip, onSelectItem, onDataSaved, onClose, onJobStarted,
}: Props) {
  const t = useT();
  const { lang } = useLanguage();
  const withTerms = useTermText();
  const titleId = useId();
  const contentId = useId();
  const blockedNoticeId = useId();
  const [localTab, setLocalTab] = useState<PanelTab>("overview");
  const [starting, setStarting] = useState(false);
  const [jobError, setJobError] = useState<string>();
  const [confirmRerun, setConfirmRerun] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [exportRevision, setExportRevision] = useState(0);
  const [exportToast, setExportToast] = useState<number>();
  const phase = nodeId === "E1" ? 1 : nodeId === "E2" ? 2 : undefined;
  const { data: exports, error: exportsError } = useExports(runId, phase, (dataRevision ?? 0) + exportRevision);
  const selectedTab = panelTab(phase, tab ?? localTab);
  const selectTab = onSelectTab ?? setLocalTab;
  const status = report?.status;
  const isApi = node?.cost === "api";
  const hasOutput = report?.has_output ?? (status === "run" || status === "reuse");
  const disabledReason = starting ? t("job.starting")
    : busy || status === "running" ? t("job.busy")
    : reportLoading ? t("panel.loading")
    : !report ? t("panel.status_unavailable") : undefined;

  useEffect(() => {
    if (exportToast === undefined) return;
    const timer = window.setTimeout(() => setExportToast(undefined), 4000);
    return () => window.clearTimeout(timer);
  }, [exportToast, exportRevision]);

  async function runStep() {
    if (!runId || disabledReason) return;
    setStarting(true);
    setJobError(undefined);
    try {
      onJobStarted(await startJob(runId, [nodeId.toLowerCase()], hasOutput, lang));
    } catch (error) {
      setJobError((error as Error).message);
    } finally {
      setStarting(false);
    }
  }

  function requestRun() {
    if (!runId || disabledReason) return;
    if (hasOutput) setConfirmRerun(true);
    else void runStep();
  }

  function exported(count: number) {
    setExportOpen(false);
    setExportToast(count);
    setExportRevision((revision) => revision + 1);
    onDataSaved?.();
  }

  const action = phase ? "export_dataset"
    : hasOutput || nodeId === "T3e" ? "rerun" : nodeId === "P2.4" ? "create_review" : "run";
  const blockedCode = report?.blocked_reason;
  const blockedCount = report?.blocked_count ?? 0;
  const stepBlock = blockedCode ? t(
    blockedCode === "phase1_validation_failed" && blockedCount === 1 ? "job.phase1_validation_failed_one" : `job.${blockedCode}`,
    { count: blockedCount },
  ) : undefined;
  const actionReason = (phase === 1 ? stepBlock : undefined) ?? disabledReason ?? stepBlock
    ?? (phase && !report?.available ? t("data.export.no_samples") : undefined);
  const handleAction = phase ? () => setExportOpen(true) : requestRun;

  const panel = (apiAction?: ReactNode, apiDetails?: ReactNode) => (
    <TermContextProvider lane={node?.lane}>
      <aside className="node-panel" aria-labelledby={titleId}>
        <header className="node-panel-header">
          <div className="node-panel-heading">
            <div className="node-panel-meta">
              <span className="mono">{nodeId}</span>
              {runId && (
                <span className={`node-status${status ? ` pipeline-status-${status}` : ""}`}>
                  {t(status ? nodeStatusKey(status, !!phase) : reportLoading ? "panel.loading" : "panel.status_unavailable")}
                </span>
              )}
            </div>
            <h2 id={titleId}>{withTerms(t(`node.${nodeId}.name`))}</h2>
          </div>
          {runId && nodeId !== "raw" && (apiAction ?? (
            <button className={`node-action${nodeId === "P2.4" && selectedTab === "data" ? " node-action-secondary" : ""}`}
              type="button" disabled={!!actionReason} title={actionReason} onClick={handleAction}
              aria-describedby={stepBlock && selectedTab === "overview" ? blockedNoticeId : undefined}>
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
              {panelTabs(phase).map((id) => (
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
              {selectedTab === "overview" && <>
                <NodePurpose nodeId={nodeId} node={node} />
                {stepBlock && <p id={blockedNoticeId}
                  className={phase === 1 ? "node-blocked-notice node-blocked-warning" : "node-blocked-notice"}
                  role="status">{stepBlock}</p>}
              </>}
              {phase ? (
                selectedTab === "technical"
                  ? <ExportTechnical entries={exports} error={exportsError} />
                  : <ExportOverview runId={runId} entries={exports} error={exportsError} nodeId={nodeId} report={report} reportLoading={reportLoading} />
              ) : selectedTab === "technical" ? (
                <TechnicalTab
                  runId={runId}
                  nodeId={nodeId}
                  hasStepFiles={node ? node.kind === "step" : nodeId !== "raw"}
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
                  runId={runId} nodeId={nodeId} clips={clips} clip={clip} itemKey={itemKey}
                  report={report} reportLoading={reportLoading} dataRevision={dataRevision}
                  onSelectClip={onSelectClip} onSelectItem={onSelectItem} onSaved={onDataSaved}
                  onRun={nodeId === "T3e" ? requestRun : undefined} runDisabledReason={disabledReason}
                />
              ) : reportLoading ? <p className="muted">{t("panel.loading")}</p> : (
                <OverviewTab nodeId={nodeId} report={report} />
              )}
            </div>
          </>
        ) : <DefinitionPanel nodeId={nodeId} checks={node?.checks} metrics={node?.metrics} />}
        {runId && phase && exportOpen && (
          <ExportDialog runId={runId} phase={phase} revision={dataRevision} jobBusy={busy}
            onClose={() => setExportOpen(false)} onExported={exported} />
        )}
        {phase && <div className="export-toast-region" role="status">
          {exportToast !== undefined && <span className="export-toast">
            {t("data.export.finished", { count: exportToast })}
          </span>}
        </div>}
        {confirmRerun && (
          <ConfirmDialog title={t("job.rerun_title", { step: t(`node.${nodeId}.name`) })}
            message={t("job.confirm_overwrite")} confirmLabel={t("action.rerun")}
            onClose={() => setConfirmRerun(false)}
            onConfirm={() => { setConfirmRerun(false); void runStep(); }} />
        )}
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
