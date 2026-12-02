import { useEffect, useState } from "react";
import { clipLabel, getFiles, getJobLog, getRunJobs, type FileInfo, type Job, type NodeStatus } from "../api";
import FileView from "../components/FileView";
import { useT } from "../i18n";
import RawConversation from "../views/RawConversation";

const tokenizerConfig = "data/hf/Alpamayo2-Super/config.json";
const configFiles: Record<string, string[]> = {
  T1: ["configs/prep.yaml"],
  T3: ["configs/cut_in.yaml"],
  T4: ["configs/split.yaml"],
  "P1.1": [tokenizerConfig],
  "P2.1": ["configs/coc.yaml"],
  "P2.2": ["configs/coc.yaml"],
  "P2.3": ["configs/coc.yaml"],
  "P2.5": [tokenizerConfig],
};

interface Props {
  runId: string;
  nodeId: string;
  hasStepFiles: boolean;
  perClip: boolean;
  clips: string[];
  clip?: string | null;
  onSelectClip?: (clip: string) => void;
  status?: NodeStatus;
  activeJobId?: string;
  dataRevision?: number;
}

type LogState = { jobId: string; status: Job["status"]; lines: string[] } | "empty" | "failed";

function StepLog({ runId, nodeId, status, activeJobId }: Pick<Props, "runId" | "nodeId" | "status" | "activeJobId">) {
  const t = useT();
  const [log, setLog] = useState<LogState>();
  useEffect(() => {
    let live = true;
    let timer: number | undefined;
    let lines: string[] = [];

    async function loadLog(jobId: string, since: number) {
      try {
        const update = await getJobLog(jobId, since);
        if (!live) return;
        if (update.lines.length) lines = [...lines, ...update.lines];
        setLog({ jobId, status: update.status, lines });
        if (update.status === "running") {
          timer = window.setTimeout(() => { void loadLog(jobId, update.next); }, 1200);
        }
      } catch {
        if (live) setLog("failed");
      }
    }

    getRunJobs(runId, nodeId)
      .then(([latest]) => {
        if (!live) return;
        if (latest) void loadLog(latest.job_id, 0);
        else setLog("empty");
      })
      .catch(() => { if (live) setLog("failed"); });
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [runId, nodeId, status, activeJobId]);

  if (!log) return <p className="muted">{t("panel.loading")}</p>;
  if (log === "empty") return <p className="muted">{t("technical.no_job")}</p>;
  if (log === "failed") return <p className="error">{t("technical.log_error")}</p>;

  return (
    <div className="technical-log-body">
      <code>{log.jobId}</code>
      <span>{t(`job.status.${log.status}`)}</span>
      {log.lines.length
        ? <pre className="textfile">{log.lines.join("\n")}</pre>
        : <p className="muted">{t("technical.no_log")}</p>}
    </div>
  );
}

function StepFiles({ runId, nodeId, clip, hasStepFiles, needsClip, dataRevision }: {
  runId: string;
  nodeId: string;
  clip?: string;
  hasStepFiles: boolean;
  needsClip: boolean;
  dataRevision?: number;
}) {
  const t = useT();
  const canListFiles = hasStepFiles && (!needsClip || !!clip);
  const [open, setOpen] = useState(false);
  const [result, setResult] = useState<FileInfo[] | "failed">();

  useEffect(() => {
    if (!canListFiles) return;
    let live = true;
    getFiles(runId, nodeId, clip)
      .then((files) => { if (live) setResult(files); })
      .catch(() => { if (live) setResult("failed"); });
    return () => { live = false; };
  }, [runId, nodeId, clip, canListFiles, dataRevision]);

  const files = Array.isArray(result) ? result : [];
  const groups = new Map<FileInfo["kind"], FileInfo[]>();
  for (const file of files) {
    const group = groups.get(file.kind);
    if (group) group.push(file);
    else groups.set(file.kind, [file]);
  }

  let notice: string | undefined;
  if (!hasStepFiles) notice = t("technical.no_file_list");
  else if (result === "failed") notice = t("technical.files_error");
  else if (canListFiles && !result) notice = t("panel.loading");

  const count = t("technical.file_count", {
    kinds: groups.size,
    kind_label: t(groups.size === 1 ? "technical.kind_one" : "technical.kind_other"),
    files: files.length,
    file_label: t(files.length === 1 ? "technical.file_one" : "technical.file_other"),
  });

  return (
    <details className="technical-output" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary><span>{t("panel.outputs")}</span><span className="technical-count">{notice ?? count}</span></summary>
      {open && (
        <div className="technical-section-body">
          {files.length === 0 ? (
            <p className={result === "failed" ? "error" : "muted"}>{notice ?? t("technical.no_files")}</p>
          ) : (
            [...groups].map(([kind, entries]) => (
              <section className="technical-file-group" key={kind}>
                <h3>{t(`file.kind.${kind}`)} <span className="muted">({entries.length})</span></h3>
                {entries.map((file) => <FileView key={file.path} runId={runId} file={file} />)}
              </section>
            ))
          )}
        </div>
      )}
    </details>
  );
}

export default function TechnicalTab({ runId, nodeId, hasStepFiles, perClip, clips, clip, onSelectClip,
  status, activeJobId, dataRevision }: Props) {
  const t = useT();
  const [localClip, setLocalClip] = useState<string>();
  const [logOpen, setLogOpen] = useState(false);
  const requestedClip = clip ?? localClip;
  const selectedClip = requestedClip && clips.includes(requestedClip) ? requestedClip : clips[0];
  const configs = configFiles[nodeId] ?? [];

  return (
    <div className="technical-tab">
      {perClip && clips.length > 0 && (
        <label className="technical-clip">
          {t("technical.clip")}
          <select value={selectedClip} onChange={(event) => (onSelectClip ?? setLocalClip)(event.target.value)}>
            {clips.map((id) => <option key={id} value={id} title={id}>{clipLabel(id)}</option>)}
          </select>
        </label>
      )}
      <StepFiles
        key={perClip ? selectedClip : undefined}
        runId={runId}
        nodeId={nodeId}
        clip={perClip ? selectedClip : undefined}
        hasStepFiles={hasStepFiles}
        needsClip={perClip}
        dataRevision={dataRevision}
      />
      {nodeId === "P1.2" && <RawConversation runId={runId} revision={dataRevision} />}
      <details className="technical-params">
        <summary>{t("technical.parameters")}</summary>
        <div className="technical-section-body">
          {configs.length
            ? <ul className="artifact-list">{configs.map((path) => <li key={path}><code>{path}</code></li>)}</ul>
            : <p className="muted">{t("technical.no_config")}</p>}
        </div>
      </details>
      <details className="technical-log" onToggle={(event) => setLogOpen(event.currentTarget.open)}>
        <summary>{t("technical.log")}</summary>
        {logOpen && <div className="technical-section-body">
          <StepLog runId={runId} nodeId={nodeId} status={status} activeJobId={activeJobId} />
        </div>}
      </details>
    </div>
  );
}
