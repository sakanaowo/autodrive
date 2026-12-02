import { useEffect, useState, type ComponentType } from "react";
import { clipLabel, getFiles, getRawClips, type FileInfo, type NodeReport, type RawClip } from "../api";
import { useRunJson } from "../hooks";
import { useT } from "../i18n";
import { P22View, P23View } from "../views/CocView";
import ConversationView from "../views/ConversationView";
import ExportView from "../views/ExportView";
import P21View from "../views/P21View";
import ReviewView from "../views/ReviewView";
import { P11View, P25View } from "../views/SamplesView";
import T1View from "../views/T1View";
import T2View from "../views/T2View";
import T3View from "../views/T3View";
import T3eView from "../views/T3eView";
import { ClipIssues, findFile, ViewStatus, type StepViewProps } from "../views/common";
import ReportError from "./ReportError";

interface DataViewProps extends StepViewProps {
  clips: string[];
}

function RawView({ clips }: DataViewProps) {
  const t = useT();
  const [result, setResult] = useState<{ folders: Map<string, RawClip> } | { error: string }>();
  useEffect(() => {
    if (!clips.length) return;
    let live = true;
    getRawClips(clips)
      .then((rows) => { if (live) setResult({ folders: new Map(rows.map((row) => [row.clip_id, row])) }); })
      .catch((error: Error) => { if (live) setResult({ error: error.message }); });
    return () => { live = false; };
  }, [clips]);

  if (!clips.length) return <p className="muted">{t("data.no_clip")}</p>;
  if (!result) return <p className="muted">{t("panel.loading")}</p>;
  if ("error" in result) return <p className="error">{t("data.raw_error", { error: result.error })}</p>;

  return (
    <table className="grid raw-clips">
      <thead><tr><th>{t("data.clip")}</th><th>{t("data.raw_folder")}</th></tr></thead>
      <tbody>{clips.map((id) => {
        const folder = result.folders.get(id);
        const missing = folder?.missing;
        return (
          <tr key={id}>
            <td><code>{id}</code></td>
            <td>
              {t(!folder ? "data.raw_missing" : !missing ? "data.raw_present"
                : missing.length ? "data.raw_check_missing" : "data.raw_check_passed")}
              {!!missing?.length && <ClipIssues missing={missing} />}
            </td>
          </tr>
        );
      })}</tbody>
    </table>
  );
}

function SplitView({ runId, files }: StepViewProps) {
  const t = useT();
  const path = findFile(files, /\/split\.json$/)?.path ?? null;
  const { data, error } = useRunJson<{ clips: Record<string, { split: string; cell: string }> }>(runId, path);
  if (!path) return <p className="muted">{t("panel.no_result")}</p>;
  if (error) return <p className="error">{t("data.files_error", { error })}</p>;
  if (!data) return <p className="muted">{t("panel.loading")}</p>;

  return (
    <div className="data-table-scroll">
      <table className="grid">
        <thead><tr><th>{t("data.split")}</th><th>{t("data.clip")}</th><th>{t("data.split_cell")}</th></tr></thead>
        <tbody>
          {["train", "val", "test"].flatMap((split) =>
            Object.entries(data.clips).filter(([, assignment]) => assignment.split === split).map(([id, assignment]) => (
              <tr key={id}><td>{t(`data.split.${split}`)}</td><td><code>{id}</code></td><td>{assignment.cell}</td></tr>
            )),
          )}
        </tbody>
      </table>
    </div>
  );
}

export const DATA_VIEWS: Record<string, ComponentType<DataViewProps>> = {
  raw: RawView,
  T1: T1View,
  T2: T2View,
  T3: T3View,
  T3e: T3eView,
  T4: SplitView,
  "P1.1": P11View,
  "P1.2": ConversationView,
  "P2.1": P21View,
  "P2.2": P22View,
  "P2.3": P23View,
  "P2.4": ReviewView,
  "P2.5": P25View,
};

// T3e scores are run-wide artifacts. P1.1 samples are stored run-wide but browsed by clip.
const clipViews = new Set(["T1", "T2", "T3", "T3e", "P1.1", "P2.1"]);
const fileViews = new Set(["T1", "T3", "T3e", "T4", "P1.2"]);
const clipFiles = new Set(["T1", "T3"]);

interface Props {
  runId: string;
  nodeId: string;
  clips: string[];
  clip?: string | null;
  report?: NodeReport;
  reportLoading?: boolean;
  dataRevision?: number;
  busy?: boolean;
  onSelectClip?: (clip: string) => void;
  onSaved?: () => void;
  onRun?: () => void;
  runDisabledReason?: string;
}

function DataContent({
  runId, nodeId, clips, clip, report, dataRevision, onSaved, onRun, runDisabledReason, noResult,
}: Props & { clip: string; noResult: boolean }) {
  const t = useT();
  const [files, setFiles] = useState<FileInfo[]>();
  const [error, setError] = useState<string>();
  const needsFiles = fileViews.has(nodeId);
  const fileClip = clipFiles.has(nodeId) ? clip : undefined;
  const View = Object.hasOwn(DATA_VIEWS, nodeId) ? DATA_VIEWS[nodeId] : undefined;

  useEffect(() => {
    if (!needsFiles) return;
    let live = true;
    getFiles(runId, nodeId, fileClip)
      .then((files) => {
        if (!live) return;
        setFiles(files);
        setError(undefined);
      })
      .catch((error: Error) => { if (live) setError(error.message); });
    return () => { live = false; };
  }, [runId, nodeId, fileClip, needsFiles, dataRevision]);

  if (!View) return <p className="muted">{t("panel.no_result")}</p>;
  if (needsFiles && !files) {
    return error
      ? <p className="error">{t("data.files_error", { error })}</p>
      : <p className="muted">{t("panel.loading")}</p>;
  }

  return (
    <>
      {nodeId === "T3e" && noResult && !report?.error && <ViewStatus noResult />}
      <View runId={runId} clips={clips} clip={clip} files={files ?? []} revision={dataRevision}
        noResult={noResult} onSaved={onSaved} onRun={onRun} runDisabledReason={runDisabledReason} />
    </>
  );
}

export default function DataTab({ runId, nodeId, clips, clip, report, reportLoading, dataRevision, busy,
  onSelectClip, onSaved, onRun, runDisabledReason }: Props) {
  const t = useT();
  const [localClip, setLocalClip] = useState<string>();
  const requestedClip = clip ?? localClip;
  const selectedClip = requestedClip && clips.includes(requestedClip) ? requestedClip : clips[0] ?? "";
  const showClip = clipViews.has(nodeId);
  const phase = nodeId === "E1" ? 1 : nodeId === "E2" ? 2 : null;
  const noResult = !report?.available || report.status === "not_run" || report.status === "n_a";
  const showData = !noResult || nodeId === "raw" || nodeId === "T3e";
  // Keep human edit forms mounted while refreshing their step's artifacts.
  const contentRevision = nodeId === "T3e" || nodeId === "P2.4" ? undefined : dataRevision;

  return (
    <div className="data-tab">
      {showClip && selectedClip && (
        <label className="data-clip">
          {t("data.clip")}
          <select value={selectedClip} onChange={(event) => (onSelectClip ?? setLocalClip)(event.target.value)}>
            {clips.map((id) => <option key={id} value={id} title={id}>{clipLabel(id)}</option>)}
          </select>
        </label>
      )}
      {report?.error && <ReportError error={report.error} />}
      {phase ? <ExportView runId={runId} phase={phase} revision={dataRevision} jobBusy={busy} onExported={onSaved} />
        : reportLoading && nodeId !== "raw" ? <ViewStatus />
        : !showData ? !report?.error && <ViewStatus noResult />
        : showClip && !selectedClip ? <p className="muted">{t("data.no_clip")}</p> : (
        <DataContent
          key={JSON.stringify([runId, nodeId, showClip ? selectedClip : null, contentRevision])}
          runId={runId}
          nodeId={nodeId}
          clips={clips}
          clip={selectedClip}
          report={report}
          onSaved={onSaved}
          onRun={onRun}
          runDisabledReason={runDisabledReason}
          dataRevision={dataRevision}
          noResult={noResult}
        />
      )}
    </div>
  );
}
