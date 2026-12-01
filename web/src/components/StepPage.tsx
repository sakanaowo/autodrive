import { useEffect, useState, type ComponentType } from "react";
import { getFiles, statusText, type FileInfo, type Step } from "../api";
import type { StepViewProps } from "../views/common";
import FileView from "./FileView";
import JobPanel from "./JobPanel";

interface Props {
  runId: string;
  step: Step;
  clip?: string;
  /** Step-specific view drawing the step's data; the generic file list stays below it, collapsed. */
  view?: ComponentType<StepViewProps>;
  hasKey?: boolean;
  /** Bumped when a job ends: the files and the view load again. */
  rev?: number;
  /** A job of this step ended: the page reloads the run status and the step's files. */
  onFinished?: () => void;
}

/** Collapsed list of every file of the step; the files load only once it is opened. */
function AllFiles({ runId, files }: { runId: string; files: FileInfo[] }) {
  const [open, setOpen] = useState(false);
  return (
    <details className="allfiles" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>Tất cả file ({files.length})</summary>
      {open && files.map((f) => <FileView key={f.path} runId={runId} file={f} />)}
    </details>
  );
}

export default function StepPage({ runId, step, clip, view: View, hasKey = false, rev = 0, onFinished = () => undefined }: Props) {
  const [files, setFiles] = useState<FileInfo[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    setFiles(null);
    setError(null);
    if (step.per_clip && !clip) { setFiles([]); return; }
    getFiles(runId, step.id, clip)
      .then((f) => live && setFiles(f))
      .catch((e: Error) => live && setError(e.message));
    return () => { live = false; };
  }, [runId, step.id, step.per_clip, clip, rev]);

  const st = step.status;
  return (
    <article className="steppage">
      <header>
        <h1><span className="mono">{step.id}</span> {step.title}</h1>
        <p className="does">{step.does}</p>
      </header>
      <dl className="meta">
        <dt>Trạng thái</dt>
        <dd>
          <span className={`badge badge-${st.how ?? "none"}`}>{statusText(st)}</span>
          {st.note && <div className="muted">{st.note}</div>}
        </dd>
        <dt>Đầu vào</dt>
        <dd>{step.inputs.length ? step.inputs.map((x) => <code key={x}>{x}</code>) : <span className="muted">không</span>}</dd>
        <dt>Đầu ra</dt>
        <dd>{step.outputs.length ? step.outputs.map((x) => <code key={x}>{x}</code>) : <span className="muted">không</span>}</dd>
      </dl>
      <JobPanel runId={runId} step={step} hasKey={hasKey} onFinished={onFinished} />
      {View && clip && files && files.length > 0 && <View key={rev} runId={runId} clip={clip} files={files} onFinished={onFinished} />}
      {View && clip && files && files.length > 0 ? (
        <AllFiles runId={runId} files={files} />
      ) : (
        <section>
          <h2>File</h2>
          {error && <p className="error">Lỗi: {error}</p>}
          {files === null && !error && <p className="muted">Đang tải...</p>}
          {files && files.length === 0 && <p className="muted">Chưa chạy: chưa có file.</p>}
          {files?.map((f) => <FileView key={f.path} runId={runId} file={f} />)}
        </section>
      )}
    </article>
  );
}
