import { useEffect, useState, type FormEvent } from "react";
import { addClip, clipLabel, createRun, getRawClips, type RawClip } from "../api";
import { useT } from "../i18n";
import { useDataFormatting } from "../views/common";
import Dialog from "./Dialog";
import FolderPicker from "./FolderPicker";

interface Props {
  onClose: () => void;
  onCreated: (runId: string) => void;
}

export default function RunDialog({ onClose, onCreated }: Props) {
  const t = useT();
  const format = useDataFormatting();
  const [clips, setClips] = useState<RawClip[]>();
  const [chosen, setChosen] = useState<Set<string>>(new Set());
  const [listError, setListError] = useState(false);
  const [picker, setPicker] = useState(false);
  const [runError, setRunError] = useState(false);
  const [creating, setCreating] = useState(false);
  const loading = !clips && !listError;

  useEffect(() => {
    let live = true;
    getRawClips(undefined, true).then((rows) => {
      if (!live) return;
      setClips(rows);
      setChosen(new Set(rows.filter(({ missing }) => !missing?.length).map(({ clip_id }) => clip_id)));
    }).catch(() => {
      if (live) setListError(true);
    });
    return () => { live = false; };
  }, []);

  function toggle(clip: string) {
    setChosen((previous) => {
      const next = new Set(previous);
      if (next.has(clip)) next.delete(clip);
      else next.add(clip);
      return next;
    });
  }

  async function submitClip(path: string, clip?: RawClip) {
    if (!clip) return;
    const { clip_id } = await addClip(path);
    setClips((rows) => [...(rows ?? []).filter((row) => row.clip_id !== clip_id), { ...clip, clip_id }]
      .sort((a, b) => a.clip_id.localeCompare(b.clip_id)));
    setChosen((ids) => new Set([...ids, clip_id]));
    setPicker(false);
  }

  async function submitRun(event: FormEvent) {
    event.preventDefault();
    if (!chosen.size || creating) return;
    setCreating(true);
    setRunError(false);
    try {
      const { run_id } = await createRun([...chosen]);
      onCreated(run_id);
    } catch {
      setRunError(true);
      setCreating(false);
    }
  }

  return (
    <>
      <Dialog title={t("action.new_run")} onClose={onClose} busy={creating} className="run-dialog">
        <form onSubmit={submitRun}>
          {loading && <p className="muted">{t("panel.loading")}</p>}
          {listError && <p className="error" role="alert">{t("run.list_failed")}</p>}
          {clips?.length === 0 && <p className="muted">{t("run.no_raw_clips")}</p>}
          {!!clips?.length && (
            <div className="run-clip-table">
              <table className="check-table" aria-label={t("run.raw_clips")}>
                <thead><tr>
                  <th scope="col"><span className="visually-hidden">{t("folder.choose_clip_hint")}</span></th>
                  {["clip", "raw_vehicle", "raw_duration", "raw_check"].map((key) => (
                    <th scope="col" key={key}>{t(`data.${key}`)}</th>
                  ))}
                </tr></thead>
                <tbody>{clips.map((clip) => {
                  const id = clip.clip_id;
                  const label = clipLabel(id);
                  const incomplete = !!clip.missing?.length;
                  return (
                    <tr key={id}>
                      <td><input type="checkbox" checked={chosen.has(id)} disabled={creating || incomplete}
                        aria-label={`${label} · ${clip.vehicle ?? "—"}`} onChange={() => toggle(id)} /></td>
                      <th scope="row" title={id}>{label}</th>
                      <td>{clip.vehicle ?? "—"}</td>
                      <td className="numeric">{format(clip.duration_s, "s")}</td>
                      <td><span className={incomplete ? "check-failed" : "check-passed"}>
                        {t(incomplete ? "folder.clip_bad" : "panel.passed")}
                      </span></td>
                    </tr>
                  );
                })}</tbody>
              </table>
            </div>
          )}
          <button type="button" className="plain run-add-clip" disabled={creating || loading}
            onClick={() => setPicker(true)}>{t("run.add_clip_folder")}</button>
          {runError && <p className="error" role="alert">{t("run.create_failed")}</p>}
          <footer className="actions dialog-actions">
            <button type="button" className="plain" disabled={creating} onClick={onClose}>{t("action.cancel")}</button>
            <button type="submit" disabled={!chosen.size || creating}>
              {t(creating ? "run.creating" : "run.create_count", { count: chosen.size })}
            </button>
          </footer>
        </form>
      </Dialog>
      {picker && <FolderPicker purpose="clip" onClose={() => setPicker(false)} onChoose={submitClip} />}
    </>
  );
}
