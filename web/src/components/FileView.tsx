import { useEffect, useState } from "react";
import { fileUrl, videoUrl, type FileInfo } from "../api";

const MAX_TEXT = 200 * 1024;

function TextFile({ url, size }: { url: string; size: number }) {
  const [text, setText] = useState<string | null>(null);
  const [err, setErr] = useState(false);
  useEffect(() => {
    let live = true;
    setText(null);
    setErr(false);
    fetch(url, size > MAX_TEXT ? { headers: { Range: `bytes=0-${MAX_TEXT - 1}` } } : undefined)
      .then((r) => (r.ok ? r.text() : Promise.reject(new Error(String(r.status)))))
      .then((t) => live && setText(t.slice(0, MAX_TEXT)))
      .catch(() => live && setErr(true));
    return () => { live = false; };
  }, [url, size]);
  if (err) return <p className="muted">Không đọc được file.</p>;
  if (text === null) return <p className="muted">Đang tải...</p>;
  return (
    <>
      <pre className="textfile">{text}</pre>
      {size > MAX_TEXT && <p className="muted">Đã cắt: chỉ hiện 200 KB đầu của {(size / 1024).toFixed(0)} KB.</p>}
    </>
  );
}

export default function FileView({ runId, file }: { runId: string; file: FileInfo }) {
  const url = fileUrl(runId, file.path);
  const name = file.path.split("/").pop();
  let body;
  switch (file.kind) {
    case "image": body = <img src={url} loading="lazy" alt={name} />; break;
    case "video": body = <video src={videoUrl(runId, file.path)} controls preload="metadata" />; break;
    case "json":
    case "yaml":
    case "text": body = <TextFile url={url} size={file.size} />; break;
    default: body = <a href={url} target="_blank" rel="noreferrer">Mở {name}</a>;
  }
  return (
    <figure className="fileview">
      <figcaption>
        <span className="mono">{file.path}</span>
        <span className="muted"> · {(file.size / 1024).toFixed(1)} KB</span>
      </figcaption>
      {body}
    </figure>
  );
}
