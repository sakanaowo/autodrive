import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { addClip, clipLabel, createRun, getRawClips } from "../api";
import { useT } from "../i18n";
import { ClipIssues } from "../views/common";

interface Props {
  onClose: () => void;
  onCreated: (runId: string) => void;
}

const modes = ["smoke", "full"] as const;

export default function RunDialog({ onClose, onCreated }: Props) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const [mode, setMode] = useState<typeof modes[number]>("smoke");
  const [clips, setClips] = useState<string[]>([]);
  const [chosen, setChosen] = useState<Set<string>>(new Set());
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState<string>();
  const [path, setPath] = useState("");
  const [added, setAdded] = useState<string>();
  const [clipError, setClipError] = useState<{ message: string; missing: string[] }>();
  const [runError, setRunError] = useState<string>();
  const [pending, setPending] = useState<"clip" | "run">();

  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);

  useEffect(() => {
    let live = true;
    getRawClips().then((rows) => {
      if (!live) return;
      const ids = rows.map(({ clip_id }) => clip_id);
      setClips(ids);
      setChosen(new Set(ids));
    }).catch((error: Error) => {
      if (live) setListError(error.message);
    }).finally(() => {
      if (live) setLoading(false);
    });
    return () => { live = false; };
  }, []);

  const toggle = (clip: string) => {
    setChosen((previous) => {
      const next = new Set(previous);
      if (next.has(clip)) next.delete(clip);
      else next.add(clip);
      return next;
    });
  };

  async function submitClip(event: FormEvent) {
    event.preventDefault();
    if (!path.trim() || loading || pending) return;
    setPending("clip");
    setClipError(undefined);
    setAdded(undefined);
    try {
      const { clip_id } = await addClip(path.trim());
      setClips((ids) => [...new Set([...ids, clip_id])].sort());
      setChosen((ids) => new Set([...ids, clip_id]));
      setAdded(clip_id);
      setPath("");
    } catch (error) {
      const failure = error as Error & { missing?: string[] };
      setClipError({ message: failure.message, missing: failure.missing ?? [] });
    } finally {
      setPending(undefined);
    }
  }

  async function submitRun(event: FormEvent) {
    event.preventDefault();
    if (!chosen.size || pending) return;
    setPending("run");
    setRunError(undefined);
    try {
      const { run_id } = await createRun(mode, [...chosen]);
      onCreated(run_id);
    } catch (error) {
      setRunError((error as Error).message);
    } finally {
      setPending(undefined);
    }
  }

  return (
    <dialog
      ref={dialog}
      className="modalbox run-dialog"
      aria-labelledby={titleId}
      onCancel={(event) => { event.preventDefault(); if (!pending) onClose(); }}
    >
      <h2 id={titleId}>{t("action.new_run")}</h2>
      <fieldset disabled={!!pending}>
        <legend>{t("run.raw_clips")}</legend>
        {loading && <p className="muted">{t("panel.loading")}</p>}
        {listError && <p className="error" role="alert">{t("data.raw_error", { error: listError })}</p>}
        {!loading && !listError && clips.length === 0 && <p className="muted">{t("run.no_raw_clips")}</p>}
        {clips.map((id) => (
          <label key={id} className="radio">
            <input type="checkbox" checked={chosen.has(id)} onChange={() => toggle(id)} />{" "}
            {clipLabel(id) !== id && <>{clipLabel(id)}{" "}</>}<code>{id}</code>
          </label>
        ))}
      </fieldset>
      <form onSubmit={submitClip}>
        <fieldset disabled={!!pending}>
          <legend>{t("run.add_clip_folder")}</legend>
          <label>
            {t("run.clip_path")}
            <input className="pathinput mono" value={path} onChange={(event) => setPath(event.target.value)} />
          </label>
          <div className="actions">
            <button className="plain" type="submit" disabled={loading || !path.trim()}>
              {t(pending === "clip" ? "run.checking_clip" : "run.check_add_clip")}
            </button>
            {added && <span role="status">{t("run.clip_added", { clip: added })}</span>}
          </div>
          {clipError && (
            <div className="error" role="alert">
              {clipError.missing.length > 0 ? (
                <>{t("data.raw_check_missing")}<ClipIssues missing={clipError.missing} /></>
              ) : t("run.add_clip_error", { error: clipError.message })}
            </div>
          )}
        </fieldset>
      </form>
      <form onSubmit={submitRun}>
        <fieldset disabled={!!pending}>
          <legend>{t("run.mode")}</legend>
          {modes.map((value) => (
            <label key={value} className="radio">
              <input type="radio" name="mode" checked={mode === value} onChange={() => setMode(value)} />{" "}
              <code>{value}</code> · {t(`run.mode.${value}`)}
            </label>
          ))}
        </fieldset>
        {runError && <p className="error" role="alert">{t("run.create_error", { error: runError })}</p>}
        <div className="actions">
          <button type="submit" disabled={!chosen.size || !!pending}>
            {t(pending === "run" ? "run.creating" : "action.create_run")}
          </button>
          <button type="button" className="plain" disabled={!!pending} onClick={onClose}>{t("action.close")}</button>
        </div>
      </form>
    </dialog>
  );
}
