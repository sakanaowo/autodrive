import { useEffect, useState, type FormEvent } from "react";
import { exportSamples, previewExport, type ExportPreview } from "../api";
import { useLanguage, useT } from "../i18n";
import { missingSourceImageCount, shortFolderName } from "../panel/export_display";
import { useDataFormatting } from "../views/common";
import Dialog from "./Dialog";
import FolderPicker from "./FolderPicker";

interface Props {
  runId: string;
  phase: 1 | 2;
  revision?: number;
  jobBusy: boolean;
  onClose: () => void;
  onExported: (count: number) => void;
}

export default function ExportDialog({ runId, phase, revision, jobBusy, onClose, onExported }: Props) {
  const t = useT();
  const { lang } = useLanguage();
  const format = useDataFormatting();
  const [outParent, setOutParent] = useState<string>();
  const [picker, setPicker] = useState(false);
  const [preview, setPreview] = useState<{ data?: ExportPreview; missingImages?: number }>();
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string>();

  useEffect(() => {
    let live = true;
    setPreview(undefined);
    previewExport(runId, { phase, out_parent: outParent })
      .then((data) => { if (live) setPreview({ data }); })
      .catch((error: unknown) => { if (live) setPreview({ missingImages: missingSourceImageCount(error) }); });
    return () => { live = false; };
  }, [runId, phase, revision, outParent]);

  const destination = outParent ?? preview?.data?.out_parent;
  const name = destination ? shortFolderName(destination) : runId;
  const notice = jobBusy && !busy ? t("job.busy")
    : !preview ? t("data.export.preview_loading")
    : preview.missingImages ? t("data.export.missing_source_images", { count: format(preview.missingImages, "count") })
    : !preview.data ? t("data.export.preview_error")
    : t("data.export.summary", {
      count: format(preview.data.samples, "count"),
      size: format(preview.data.est_size_mb, "mb"),
    });

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!preview?.data?.samples || busy || jobBusy) return;
    setBusy(true);
    setFailure(undefined);
    try {
      const { count } = await exportSamples(runId, { phase, out_parent: outParent }, lang);
      onExported(count);
    } catch (error) {
      const code = (error as { detail?: { code?: string } }).detail?.code;
      setFailure(code?.startsWith("phase1_validation_") ? (error as Error).message : t("data.export.error"));
      setBusy(false);
    }
  }

  return (
    <>
      <Dialog title={t("data.export.title", { phase })} onClose={onClose} busy={busy} className="export-dialog">
        <form onSubmit={submit}>
          <p className={`export-summary ${preview?.data ? "numeric" : preview?.missingImages ? "error" : "muted"}`}
            role="status">{notice}</p>
          <div className="export-target">
            <div>
              <span>{t("data.export.folder")}</span>
              <strong title={destination}>{name === runId ? t("folder.run_default") : name}</strong>
            </div>
            <button type="button" className="plain" disabled={busy}
              onClick={() => setPicker(true)}>{t("data.export.change_folder")}</button>
          </div>
          {failure && <p className="error" role="alert">{failure}</p>}
          <footer className="actions dialog-actions">
            <button type="button" className="plain" disabled={busy} onClick={onClose}>{t("action.cancel")}</button>
            <button type="submit" disabled={busy || jobBusy || !preview?.data?.samples}>
              {t(busy ? "data.export.in_progress" : "action.export")}
            </button>
          </footer>
        </form>
      </Dialog>
      {picker && <FolderPicker purpose="export" runId={runId} initialPath={destination}
        onClose={() => setPicker(false)} onChoose={(path) => {
          setOutParent(path);
          setFailure(undefined);
          setPicker(false);
        }} />}
    </>
  );
}
