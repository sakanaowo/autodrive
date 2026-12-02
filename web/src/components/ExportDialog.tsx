import { useEffect, useId, useMemo, useState, type FormEvent } from "react";
import { clipLabel, exportSamples, previewExport, type ExportPreview, type ExportScope, type ExportSelection } from "../api";
import { useSamples } from "../hooks";
import { useT } from "../i18n";
import { missingSourceImageCount } from "../panel/export_display";
import { useDataFormatting } from "../views/common";
import Dialog from "./Dialog";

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
  const format = useDataFormatting();
  const countId = useId();
  const { data: samples, error: samplesError } = useSamples(runId, phase, revision);
  const [scope, setScope] = useState<ExportScope>("all");
  const [requested, setRequested] = useState<string>();
  const [checked, setChecked] = useState<Set<string>>(new Set());
  const [result, setResult] = useState<{ selection: ExportSelection; data?: ExportPreview; missingImages?: number }>();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);

  const count = samples?.count ?? 0;
  const n = Number(requested ?? Math.min(4, count));
  const selection = useMemo<ExportSelection | undefined>(() => {
    if (!samples?.count) return;
    if (scope === "all") return { phase };
    if (scope === "even") return Number.isInteger(n) && n >= 1 && n <= samples.count ? { phase, n } : undefined;
    const ids = samples.items.filter(({ id }) => checked.has(id)).map(({ id }) => id);
    if (ids.length) return { phase, ids };
  }, [scope, n, checked, samples, phase]);

  useEffect(() => {
    if (!selection) return;
    let live = true;
    previewExport(runId, selection)
      .then((data) => { if (live) setResult({ selection, data }); })
      .catch((error: unknown) => { if (live) setResult({ selection, missingImages: missingSourceImageCount(error) }); });
    return () => { live = false; };
  }, [runId, selection]);

  const preview = result?.selection === selection ? result : undefined;
  const notice = samplesError ? t("data.export.samples_error")
    : !samples ? t("panel.loading")
    : !count ? t("data.export.no_samples")
    : jobBusy && !busy ? t("job.busy")
    : !selection ? t(scope === "even" ? "data.export.invalid_count" : "data.export.choose_samples", { count })
    : !preview ? t("data.export.preview_loading")
    : preview.missingImages ? t("data.export.missing_source_images", { count: format(preview.missingImages, "count") })
    : !preview.data ? t("data.export.preview_error")
    : t("data.export.summary", { count: format(preview.data.samples, "count"), size: format(preview.data.est_size_mb, "mb") });

  function toggle(id: string) {
    setChecked((previous) => {
      const next = new Set(previous);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!selection || !preview?.data?.samples || busy || jobBusy) return;
    setBusy(true);
    setFailed(false);
    try {
      const { count } = await exportSamples(runId, selection);
      onExported(count);
    } catch {
      setFailed(true);
      setBusy(false);
    }
  }

  return (
    <Dialog title={t("data.export.title", { phase })} onClose={onClose} busy={busy} className="export-dialog">
      <form onSubmit={submit}>
        <fieldset className="export-scopes" disabled={busy}>
          <legend>{t("data.export.scope")}</legend>
          <label className="export-scope">
            <input type="radio" name="scope" checked={scope === "all"} onChange={() => setScope("all")} />
            {t("data.export.all")}
          </label>
          <div className="export-scope">
            <input id={countId + "-scope"} type="radio" name="scope" checked={scope === "even"} onChange={() => setScope("even")} />
            <label htmlFor={countId + "-scope"}>{t("data.export.even")}</label>
            <input id={countId} type="number" min={1} max={count || undefined}
              disabled={scope !== "even" || !count} value={requested ?? (count ? n : "")}
              aria-label={t("data.export.count")} onChange={(event) => setRequested(event.target.value)} />
            <label htmlFor={countId}>{t("data.export.sample_unit")}</label>
          </div>
          <label className="export-scope">
            <input type="radio" name="scope" checked={scope === "pick"} onChange={() => setScope("pick")} />
            {t("data.export.manual")}
          </label>
          {scope === "pick" && !!count && (
            <div className="export-picker">
              <table className="check-table">
                <thead><tr>
                  <th scope="col"><span className="visually-hidden">{t("data.export.manual")}</span></th>
                  <th scope="col">{t("data.clip")}</th><th scope="col">{t("data.export.time_column")}</th>
                  {phase === 2 && <th scope="col">{t("data.export.source")}</th>}
                </tr></thead>
                <tbody>
                  {samples?.items.map(({ id, clip_id, t0_s, cot_source }) => (
                    <tr key={id}>
                      <td><input type="checkbox" checked={checked.has(id)} onChange={() => toggle(id)}
                        aria-label={t("data.export.select_sample", { clip: clipLabel(clip_id), time: format(t0_s, "s") })} /></td>
                      <td title={clip_id}>{clipLabel(clip_id)}</td>
                      <td className="numeric">{format(t0_s)}</td>
                      {phase === 2 && <td>{cot_source ? t(`metric.P2.5.source.${cot_source}`) : "—"}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </fieldset>
        <p className={`export-summary ${preview?.data ? "numeric" : preview?.missingImages ? "error" : "muted"}`}
          role="status">{notice}</p>
        {failed && <p className="error" role="alert">{t("data.export.error")}</p>}
        <footer className="actions dialog-actions">
          <button type="button" className="plain" disabled={busy} onClick={onClose}>{t("action.cancel")}</button>
          <button type="submit" disabled={busy || jobBusy || !preview?.data?.samples}>
            {t(busy ? "data.export.in_progress" : "action.export")}
          </button>
        </footer>
      </form>
    </Dialog>
  );
}
