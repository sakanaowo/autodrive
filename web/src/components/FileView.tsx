import { useEffect, useState } from "react";
import { fileUrl, videoUrl, type FileInfo } from "../api";
import { useLanguage, useT } from "../i18n";
import ImageFrame from "./ImageFrame";

const MAX_TEXT = 200 * 1024;

function TextFile({ url, size }: { url: string; size: number }) {
  const t = useT();
  const { lang } = useLanguage();
  const [text, setText] = useState<string | null>(null);
  const [err, setErr] = useState(false);
  useEffect(() => {
    let live = true;
    setText(null);
    setErr(false);
    fetch(url, size > MAX_TEXT ? { headers: { Range: `bytes=0-${MAX_TEXT - 1}` } } : undefined)
      .then((r) => (r.ok ? r.text() : Promise.reject(new Error(String(r.status)))))
      .then((contents) => live && setText(contents.slice(0, MAX_TEXT)))
      .catch(() => live && setErr(true));
    return () => { live = false; };
  }, [url, size]);
  if (err) return <p className="muted">{t("file.read_error")}</p>;
  if (text === null) return <p className="muted">{t("panel.loading")}</p>;
  return (
    <>
      <pre className="textfile">{text}</pre>
      {size > MAX_TEXT && (
        <p className="muted">{t("file.truncated", {
          limit: MAX_TEXT / 1024,
          size: (size / 1024).toLocaleString(lang, { maximumFractionDigits: 0 }),
        })}</p>
      )}
    </>
  );
}

export default function FileView({ runId, file }: { runId: string; file: FileInfo }) {
  const t = useT();
  const { lang } = useLanguage();
  const url = fileUrl(runId, file.path);
  const name = file.path.split("/").pop() ?? file.path;
  let body;
  switch (file.kind) {
    case "image": body = <ImageFrame src={url} alt={name} />; break;
    case "video": body = <video src={videoUrl(runId, file.path)} controls preload="metadata" />; break;
    case "json":
    case "yaml":
    case "text": body = <TextFile url={url} size={file.size} />; break;
    default: body = <a href={url} target="_blank" rel="noreferrer">{t("file.open", { name })}</a>;
  }
  return (
    <figure className="fileview">
      <figcaption>
        <span className="mono">{file.path}</span>
        <span className="muted"> · {t("unit.kb", {
          value: (file.size / 1024).toLocaleString(lang, { minimumFractionDigits: 1, maximumFractionDigits: 1 }),
        })}</span>
      </figcaption>
      {body}
    </figure>
  );
}
