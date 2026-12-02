import { useEffect, useState, type ComponentType } from "react";
import { clipLabel, getFiles, getRawClips, requestErrorCode, type FileInfo, type NodeReport, type RawClip } from "../api";
import { useRunJson } from "../hooks";
import { useLanguage, useT } from "../i18n";
import { P22View, P23View } from "../views/CocView";
import ConversationView from "../views/ConversationView";
import P21View from "../views/P21View";
import ReviewView from "../views/ReviewView";
import { P11View, P25View } from "../views/SamplesView";
import T1View from "../views/T1View";
import T2View from "../views/T2View";
import T3View from "../views/T3View";
import T3eView from "../views/T3eView";
import { findFile, useDataFormatting, ViewStatus, type StepViewProps } from "../views/common";
import ReportError from "./ReportError";

interface DataViewProps extends StepViewProps {
  clips: string[];
  report?: NodeReport;
}

function ClipFilter({ clips, value, onChange }: { clips: string[]; value: string; onChange: (clip: string) => void }) {
  const t = useT();
  return (
    <label className="data-clip">
      {t("data.clip")}
      <select value={value} title={value || undefined} onChange={(event) => onChange(event.target.value)}>
        <option value="">{t("data.all_clips")}</option>
        {clips.map((id) => <option key={id} value={id} title={id}>{clipLabel(id)}</option>)}
      </select>
    </label>
  );
}

function RawView({ clips, report }: DataViewProps) {
  const t = useT();
  const { lang } = useLanguage();
  const format = useDataFormatting();
  const [filter, setFilter] = useState("");
  const [result, setResult] = useState<Map<string, RawClip> | "failed">();
  useEffect(() => {
    if (!clips.length) return;
    let live = true;
    getRawClips(clips)
      .then((rows) => { if (live) setResult(new Map(rows.map((row) => [row.clip_id, row]))); })
      .catch(() => { if (live) setResult("failed"); });
    return () => { live = false; };
  }, [clips]);

  if (!clips.length) return <p className="muted">{t("data.no_clip")}</p>;
  const dateFormat = new Intl.DateTimeFormat(lang, { year: "numeric", month: "2-digit", day: "2-digit", timeZone: "UTC" });
  const rawMetric = (key: string) => {
    const value = report?.metrics.find((metric) => metric.key === key)?.value;
    return clips.length === 1 && typeof value === "string" && value ? value : undefined;
  };

  return (
    <section className="view">
      <ClipFilter clips={clips} value={filter} onChange={setFilter} />
      <section className="data-block">
        <h3>{t("data.raw_clips")}</h3>
        {!result ? <ViewStatus /> : result === "failed" ? <p className="error">{t("data.raw_load_error")}</p> : (
          <div className="data-table-scroll">
            <table className="grid raw-clips">
              <thead><tr>
                {["clip", "raw_date", "raw_vehicle", "raw_duration", "raw_cameras", "raw_check"].map((key) =>
                  <th scope="col" key={key}>{t(`data.${key}`)}</th>)}
              </tr></thead>
              <tbody>{clips.filter((id) => !filter || id === filter).map((id) => {
                const folder = result.get(id);
                const missing = folder?.missing;
                const date = rawMetric("dates") ?? folder?.date;
                return (
                  <tr key={id}>
                    <th scope="row" className="numeric" title={id}>{clipLabel(id)}</th>
                    <td className="numeric">{date ? dateFormat.format(new Date(date)) : "—"}</td>
                    <td>{rawMetric("vehicles") ?? folder?.vehicle ?? "—"}</td>
                    <td className="numeric">{format(folder?.duration_s)}</td>
                    <td className="numeric">
                      {folder?.camera_count == null ? "—" : format(folder.camera_count, "count")}
                      {folder?.expected_camera_count != null && `/${format(folder.expected_camera_count, "count")}`}
                    </td>
                    <td>{!folder ? <span className="raw-fail">{t("data.raw_missing")}</span>
                      : !missing ? t("data.raw_present")
                        : missing.length ? <ul className="clip-issues raw-fail">
                          {missing.map((issue) => <li key={issue}>{t(issue.startsWith("CAMERA/") ? "data.raw_missing_cameras"
                            : issue.startsWith("OTHERS/") ? "data.raw_missing_nav"
                              : issue === "Calibration_params/" ? "data.raw_missing_calibration"
                                : "data.raw_invalid_calibration")}</li>)}
                        </ul> : <span className="raw-pass">{t("panel.passed")}</span>}
                    </td>
                  </tr>
                );
              })}</tbody>
            </table>
          </div>
        )}
      </section>
    </section>
  );
}

function SplitView({ runId, files }: StepViewProps) {
  const t = useT();
  const [filter, setFilter] = useState("");
  const path = findFile(files, /\/split\.json$/)?.path ?? null;
  const { data, error } = useRunJson<{ clips: Record<string, { split: string; cell: string }> }>(runId, path);
  if (!path) return <p className="muted">{t("panel.no_result")}</p>;
  if (error) return <p className="error">{t("data.files_error", { error })}</p>;
  if (!data) return <p className="muted">{t("panel.loading")}</p>;

  return (
    <section className="view">
      <ClipFilter clips={Object.keys(data.clips)} value={filter} onChange={setFilter} />
      <section className="data-block">
        <h3>{t("data.split_clips")}</h3>
        <div className="data-table-scroll">
          <table className="grid">
            <thead><tr><th>{t("data.split")}</th><th>{t("data.clip")}</th><th>{t("data.split_cell")}</th></tr></thead>
            <tbody>
              {["train", "val", "test"].flatMap((split) =>
                Object.entries(data.clips).filter(([id, assignment]) => assignment.split === split && (!filter || filter === id)).map(([id, assignment]) => (
                  <tr key={id}><td>{t(`data.split.${split}`)}</td><td title={id}>{clipLabel(id)}</td><td>{assignment.cell}</td></tr>
                )),
              )}
            </tbody>
          </table>
        </div>
      </section>
    </section>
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
  itemKey?: string | null;
  report?: NodeReport;
  reportLoading?: boolean;
  dataRevision?: number;
  onSelectClip?: (clip: string) => void;
  onSelectItem?: (key: string, replace?: boolean) => void;
  onSaved?: () => void;
  onRun?: () => void;
  runDisabledReason?: string;
}

function DataContent({
  runId, nodeId, clips, clip, itemKey, report, dataRevision, onSelectItem, onSaved, onRun, runDisabledReason, noResult,
}: Props & { clip: string; noResult: boolean }) {
  const t = useT();
  const [files, setFiles] = useState<FileInfo[]>();
  const [error, setError] = useState<Error>();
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
      .catch((error: Error) => { if (live) setError(error); });
    return () => { live = false; };
  }, [runId, nodeId, fileClip, needsFiles, dataRevision]);

  if (!View) return <p className="muted">{t("panel.no_result")}</p>;
  if (needsFiles && !files) {
    if (!error) return <p className="muted">{t("panel.loading")}</p>;
    if (nodeId === "T3" || nodeId === "T3e") return <ReportError error={requestErrorCode(error)} />;
    return <p className="error">{t("data.files_error", { error: error.message })}</p>;
  }

  return (
    <>
      {nodeId === "T3e" && noResult && !report?.error && <ViewStatus noResult />}
      <View runId={runId} clips={clips} clip={clip} itemKey={itemKey} report={report} files={files ?? []}
        revision={dataRevision} noResult={noResult} onSelectItem={onSelectItem}
        onSaved={onSaved} onRun={onRun} runDisabledReason={runDisabledReason} />
    </>
  );
}

export default function DataTab({ runId, nodeId, clips, clip, itemKey, report, reportLoading, dataRevision,
  onSelectClip, onSelectItem, onSaved, onRun, runDisabledReason }: Props) {
  const t = useT();
  const [localClip, setLocalClip] = useState<string>();
  const requestedClip = clip ?? localClip;
  const selectedClip = requestedClip && clips.includes(requestedClip) ? requestedClip : clips[0] ?? "";
  const showClip = clipViews.has(nodeId);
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
      {reportLoading && nodeId !== "raw" ? <ViewStatus />
        : !showData ? !report?.error && <ViewStatus noResult />
        : showClip && !selectedClip ? <p className="muted">{t("data.no_clip")}</p> : (
        <DataContent
          key={JSON.stringify([runId, nodeId, showClip ? selectedClip : null, nodeId === "raw" ? clips : contentRevision])}
          runId={runId}
          nodeId={nodeId}
          clips={clips}
          clip={selectedClip}
          itemKey={itemKey}
          report={report}
          onSelectItem={onSelectItem}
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
