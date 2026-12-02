import { useEffect, useState, type ComponentType } from "react";
import { clipLabel, getFiles, getRawClips, type FileInfo } from "../api";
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
import { findFile, type StepViewProps } from "../views/common";

interface DataViewProps extends StepViewProps {
  clips: string[];
}

function RawView({ clips }: DataViewProps) {
  const t = useT();
  const [result, setResult] = useState<{ folders: Set<string> } | { error: string }>();
  useEffect(() => {
    let live = true;
    getRawClips()
      .then((rows) => { if (live) setResult({ folders: new Set(rows.map((row) => row.clip_id)) }); })
      .catch((error: Error) => { if (live) setResult({ error: error.message }); });
    return () => { live = false; };
  }, []);

  if (!clips.length) return <p className="muted">{t("data.no_clip")}</p>;
  if (!result) return <p className="muted">{t("panel.loading")}</p>;
  if ("error" in result) return <p className="error">{t("data.raw_error", { error: result.error })}</p>;

  return (
    <table className="grid raw-clips">
      <thead><tr><th>{t("data.clip")}</th><th>{t("data.raw_folder")}</th></tr></thead>
      <tbody>{clips.map((id) => (
        <tr key={id}>
          <td><code>{id}</code></td>
          <td>{t(result.folders.has(id) ? "data.raw_present" : "data.raw_missing")}</td>
        </tr>
      ))}</tbody>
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
  E1: ExportView,
  "P2.1": P21View,
  "P2.2": P22View,
  "P2.3": P23View,
  "P2.4": ReviewView,
  "P2.5": P25View,
  E2: ExportView,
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
  onSelectClip?: (clip: string) => void;
  onSaved?: () => void;
}

function DataContent({ runId, nodeId, clips, clip = "", onSaved }: Props & { clip: string }) {
  const t = useT();
  const [files, setFiles] = useState<FileInfo[]>();
  const [error, setError] = useState<string>();
  const [revision, setRevision] = useState(0);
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
  }, [runId, nodeId, fileClip, needsFiles, revision]);

  if (!View) return <p className="muted">{t("panel.no_result")}</p>;
  if (needsFiles && !files) {
    return error
      ? <p className="error">{t("data.files_error", { error })}</p>
      : <p className="muted">{t("panel.loading")}</p>;
  }

  return <View
    runId={runId}
    clips={clips}
    clip={clip}
    files={files ?? []}
    revision={revision}
    onSaved={onSaved}
    onFinished={() => {
      setRevision((value) => value + 1);
      onSaved?.();
    }}
  />;
}

export default function DataTab({ runId, nodeId, clips, clip, onSelectClip, onSaved }: Props) {
  const t = useT();
  const [localClip, setLocalClip] = useState<string>();
  const requestedClip = clip ?? localClip;
  const selectedClip = requestedClip && clips.includes(requestedClip) ? requestedClip : clips[0] ?? "";
  const showClip = clipViews.has(nodeId);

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
      {showClip && !selectedClip ? <p className="muted">{t("data.no_clip")}</p> : (
        <DataContent
          key={JSON.stringify([runId, nodeId, showClip ? selectedClip : null])}
          runId={runId}
          nodeId={nodeId}
          clips={clips}
          clip={selectedClip}
          onSaved={onSaved}
        />
      )}
    </div>
  );
}
