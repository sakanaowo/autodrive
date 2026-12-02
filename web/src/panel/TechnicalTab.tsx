import { useEffect, useState } from "react";
import { clipLabel, getCurrentJob, getFiles, getJobLog, type FileInfo, type Job } from "../api";
import FileView from "../components/FileView";
import { useT } from "../i18n";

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

// V1 discovers jobs only while they are current. Keep the last observed ID per run and step.
const observedJobs = new Map<string, string>();

interface Props {
  runId: string;
  nodeId: string;
  hasStepFiles: boolean;
  perClip: boolean;
  clips: string[];
  clip?: string | null;
  onSelectClip?: (clip: string) => void;
}

type LogState = { jobId: string; status: Job["status"]; lines: string[] } | "empty" | "failed";

function StepLog({ runId, nodeId }: { runId: string; nodeId: string }) {
  const t = useT();
  const [log, setLog] = useState<LogState>();
  useEffect(() => {
    const stepId = nodeId.toLowerCase();
    const key = JSON.stringify([runId, stepId]);
    let live = true;
    let timer: number | undefined;
    let jobId = observedJobs.get(key);
    let lines: string[] = [];
    let next = 0;
    let status: Job["status"] | undefined;

    async function loadLog() {
      try {
        const job = await getCurrentJob();
        if (!live) return;
        if (job?.run_id === runId && job.steps.some((step) => step.toLowerCase() === stepId) && job.job_id !== jobId) {
          jobId = job.job_id;
          observedJobs.set(key, jobId);
          lines = [];
          next = 0;
          status = undefined;
        }

        if (!jobId) {
          setLog("empty");
        } else if (!status || status === "running") {
          const update = await getJobLog(jobId, next);
          if (!live) return;
          next = update.next;
          status = update.status;
          if (update.lines.length) lines = [...lines, ...update.lines];
          setLog({ jobId, status, lines });
        } else {
          setLog({ jobId, status, lines });
        }
      } catch (error) {
        if (!live) return;
        if (jobId && (error as { status?: number }).status === 404) {
          observedJobs.delete(key);
          jobId = undefined;
        }
        setLog("failed");
      } finally {
        if (live) timer = window.setTimeout(loadLog, 1200);
      }
    }

    void loadLog();
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [runId, nodeId]);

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

function StepFiles({ runId, nodeId, clip, hasStepFiles, needsClip }: {
  runId: string;
  nodeId: string;
  clip?: string;
  hasStepFiles: boolean;
  needsClip: boolean;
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
  }, [runId, nodeId, clip, canListFiles]);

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

export default function TechnicalTab({ runId, nodeId, hasStepFiles, perClip, clips, clip, onSelectClip }: Props) {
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
      />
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
        {logOpen && <div className="technical-section-body"><StepLog runId={runId} nodeId={nodeId} /></div>}
      </details>
    </div>
  );
}
