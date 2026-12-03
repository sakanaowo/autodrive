import { useEffect, useState, type FormEvent } from "react";
import { addClip, clipLabel, createRun, getRawClips, pickFolder, type RawClip } from "../api";
import { useLanguage, useT } from "../i18n";
import { useDataFormatting } from "../views/common";
import Dialog from "./Dialog";
import FolderPicker from "./FolderPicker";
import { clipAddError, folderPickError } from "./folder_choice";

interface Props {
  onClose: () => void;
  onCreated: (runId: string) => void;
}

export default function RunDialog({ onClose, onCreated }: Props) {
  const t = useT();
  const { lang } = useLanguage();
  const format = useDataFormatting();
  const [clips, setClips] = useState<RawClip[]>();
  const [chosen, setChosen] = useState<Set<string>>(new Set());
  const [listError, setListError] = useState(false);
  const [picker, setPicker] = useState(false);
  const [pickState, setPickState] = useState<"opening" | "adding">();
  const [pickError, setPickError] = useState<string>();
  const [clipError, setClipError] = useState<{ error: unknown }>();
  const [runError, setRunError] = useState(false);
  const [creating, setCreating] = useState(false);
  const loading = !clips && !listError;
  const busy = creating || !!pickState;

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
    const { clip_id } = await addClip(path);
    const row = clip ?? await getRawClips([clip_id]).then(([item]) => item).catch(() => undefined);
    setClips((rows) => [...(rows ?? []).filter((item) => item.clip_id !== clip_id), { ...row, clip_id }]
      .sort((a, b) => a.clip_id.localeCompare(b.clip_id)));
    setChosen((ids) => new Set([...ids, clip_id]));
    setPicker(false);
  }

  async function chooseClipFolder() {
    if (busy) return;
    setPickState("opening");
    try {
      const { path } = await pickFolder({ purpose: "clip", lang });
      if (path !== null) {
        setPickError(undefined);
        setClipError(undefined);
        setPickState("adding");
        await submitClip(path).catch((error: unknown) => setClipError({ error }));
      }
    } catch (error) {
      const message = folderPickError(error);
      setClipError(undefined);
      setPickError(message === "fallback" ? undefined : message);
      if (message === "fallback") setPicker(true);
    } finally {
      setPickState(undefined);
    }
  }

  async function submitRun(event: FormEvent) {
    event.preventDefault();
    if (!chosen.size || busy) return;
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
      <Dialog title={t("action.new_run")} onClose={onClose} busy={busy} className="run-dialog">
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
                      <td><input type="checkbox" checked={chosen.has(id)} disabled={busy || incomplete}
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
          <button type="button" className="plain run-add-clip" disabled={busy || loading} aria-busy={!!pickState}
            onClick={() => void chooseClipFolder()}>
            {t(pickState === "opening" ? "folder.native_opening" : pickState === "adding" ? "run.checking_clip" : "run.add_clip_folder")}
          </button>
          {pickError && <p className="error" role="alert">{t(pickError)}</p>}
          {clipError && <p className="error" role="alert">{clipAddError(clipError.error, t)}</p>}
          {runError && <p className="error" role="alert">{t("run.create_failed")}</p>}
          <footer className="actions dialog-actions">
            <button type="button" className="plain" disabled={busy} onClick={onClose}>{t("action.cancel")}</button>
            <button type="submit" disabled={!chosen.size || busy}>
              {t(creating ? "run.creating" : "run.create_count", { count: chosen.size })}
            </button>
          </footer>
        </form>
      </Dialog>
      {picker && <FolderPicker purpose="clip" onClose={() => setPicker(false)} onChoose={submitClip} />}
    </>
  );
}
