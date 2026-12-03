import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  clipLabel, createFolder, getFolders, inspectClip, type FolderEntry, type FolderListing,
  type FolderLocation, type FolderPurpose, type RawClip,
} from "../api";
import { useT } from "../i18n";
import { shortFolderName } from "../panel/export_display";
import Dialog from "./Dialog";

interface Props {
  purpose: FolderPurpose;
  runId?: string;
  initialPath?: string;
  onClose: () => void;
  onChoose: (path: string, clip?: RawClip) => Promise<void> | void;
}

export default function FolderPicker({ purpose, runId, initialPath, onClose, onChoose }: Props) {
  const t = useT();
  const [location, setLocation] = useState<FolderLocation | undefined>(initialPath ? { path: initialPath } : undefined);
  const [listing, setListing] = useState<FolderListing>();
  const [selected, setSelected] = useState<FolderEntry>();
  const [currentClip, setCurrentClip] = useState(false);
  const [clip, setClip] = useState<RawClip>();
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState<string>();
  const [error, setError] = useState<string>();
  const currentCrumb = useRef<HTMLButtonElement>(null);
  const nameInput = useRef<HTMLInputElement>(null);
  const focusCrumb = useRef(false);
  const path = selected?.path ?? (purpose === "export" || currentClip ? listing?.path : undefined);
  const displayName = (name: string) => name === runId ? t("folder.run_default") : name;

  useEffect(() => {
    let live = true;
    getFolders(purpose, location, runId).catch((error: { status?: number }) => {
      if (purpose === "export" && location && "path" in location && location.path === initialPath
          && error.status === 403) {
        return getFolders(purpose, undefined, runId);
      }
      throw error;
    }).then((data) => {
      if (live) setListing(data);
    }).catch(() => {
      if (live) {
        setListing(undefined);
        setSelected(undefined);
        setClip(undefined);
        setError("folder.browse_failed");
      }
    }).finally(() => {
      if (live) setLoading(false);
    });
    return () => { live = false; };
  }, [purpose, location, runId, initialPath]);

  useEffect(() => {
    if (loading || !focusCrumb.current) return;
    currentCrumb.current?.focus();
    focusCrumb.current = false;
  }, [loading]);

  useEffect(() => {
    if (name !== undefined) nameInput.current?.focus();
  }, [name === undefined]);

  useEffect(() => {
    if (purpose !== "clip" || !path || loading) return;
    let live = true;
    inspectClip(path).then((data) => {
      if (live) setClip(data);
    }).catch(() => {
      if (live) setError("folder.inspect_failed");
    });
    return () => { live = false; };
  }, [purpose, path, loading]);

  function navigate(next: FolderLocation, isClip = false) {
    setLoading(true);
    setSelected(undefined);
    setClip(undefined);
    setCurrentClip(isClip);
    setName(undefined);
    setError(undefined);
    focusCrumb.current = true;
    setLocation(next);
  }

  function select(entry: FolderEntry) {
    if (entry.path === selected?.path) return;
    setSelected(entry);
    setClip(undefined);
    setError(undefined);
  }

  async function submitFolder(event: FormEvent) {
    event.preventDefault();
    if (!listing || !name?.trim() || busy) return;
    setBusy(true);
    setError(undefined);
    try {
      const folder = await createFolder(listing.path, name);
      navigate(folder);
    } catch (error) {
      const code = (error as { detail?: { code?: string } }).detail?.code;
      setError(code === "folder_exists" || code === "unsafe_folder_name" ? `folder.${code}` : "folder.mkdir_failed");
    } finally {
      setBusy(false);
    }
  }

  async function choose() {
    if (!path || busy) return;
    setBusy(true);
    setError(undefined);
    try {
      await onChoose(path, clip);
    } catch (error) {
      const failure = error as { missing?: string[]; detail?: { code?: string } };
      if (failure.missing?.length && clip) setClip({ ...clip, missing: failure.missing });
      setError(failure.detail?.code === "clip_already_added" ? "folder.clip_already_added" : "folder.choose_failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog title={t(`folder.${purpose}_title`)} onClose={onClose} busy={busy} className="folder-picker">
      <div className="folder-roots">
        {(["data", "home"] as const).map((root) => (
          <button key={root} className="plain" type="button" disabled={busy || loading}
            onClick={() => navigate({ root })}>{t(`folder.root_${root}`)}</button>
        ))}
      </div>
      <nav className="folder-crumbs" aria-label={t("folder.location")}>
        {listing?.crumbs.map(({ name, path }) => {
          const current = path === listing.path;
          return (
            <button key={path} className="plain" type="button" ref={current ? currentCrumb : undefined}
              aria-current={current ? "location" : undefined} disabled={busy || loading}
              onClick={() => { if (!current) navigate({ path }); }}>
              {displayName(name)}
            </button>
          );
        })}
      </nav>
      <div className="folder-entries" aria-busy={loading}>
        {loading ? <p className="muted">{t("panel.loading")}</p>
          : listing && (listing.entries.length === 0 ? <p className="muted">{t("folder.empty")}</p> : (
          <ul aria-label={t("folder.folders")}>
            {listing.entries.map((entry) => (
              <li key={entry.path}>
                <button type="button" className="plain folder-entry" disabled={busy}
                  aria-pressed={selected?.path === entry.path} onClick={() => select(entry)}
                  onDoubleClick={() => navigate({ path: entry.path }, entry.kind !== "dir")}
                  onKeyDown={(event) => {
                    if (event.key !== "Enter") return;
                    event.preventDefault();
                    navigate({ path: entry.path }, entry.kind !== "dir");
                  }}>
                  <span className="folder-icon" aria-hidden="true" />
                  <span className="folder-entry-name">{displayName(entry.name)}</span>
                  <span className={`folder-kind folder-${entry.kind}`}>{t(`folder.${entry.kind}`)}</span>
                </button>
              </li>
            ))}
          </ul>
        ))}
      </div>
      <p className="muted folder-key-hint">{t("folder.open_hint")}</p>
      <div className="folder-selection" aria-live="polite">
        {purpose === "clip" ? (
          !path ? t("folder.choose_clip_hint") : !clip ? t(error ? "folder.inspect_failed" : "run.checking_clip") : (
            <>
              <strong title={clip.clip_id}>{[clipLabel(clip.clip_id), clip.vehicle].filter(Boolean).join(" · ")}</strong>
              {!!clip.missing?.length ? (
                <ul className="clip-issues">
                  {clip.missing.map((issue) => <li key={issue}>{t(issue.startsWith("CAMERA/")
                    ? "folder.missing_cameras" : issue.startsWith("OTHERS/") ? "folder.missing_nav" : "folder.missing_calibration",
                  { count: clip.camera_count ?? 0, expected: clip.expected_camera_count ?? 8 })}</li>)}
                </ul>
              ) : <span>{t("folder.clip_summary", { count: clip.camera_count ?? 0, expected: clip.expected_camera_count ?? 8 })}</span>}
            </>
          )
        ) : path && <strong title={path}>{displayName(shortFolderName(path))}</strong>}
      </div>
      {name !== undefined && <form className="folder-mkdir" onSubmit={submitFolder}>
        <label>{t("folder.name")} <input ref={nameInput} value={name} disabled={busy}
          onChange={(event) => setName(event.target.value)} /></label>
        <button type="submit" className="plain" disabled={!name.trim() || busy}>{t("folder.create")}</button>
      </form>}
      {error && <p className="error" role="alert">{t(error)}</p>}
      <footer className="actions dialog-actions">
        {purpose === "export" && name === undefined && <button className="plain folder-new" type="button"
          disabled={busy || loading || !listing} onClick={() => setName("")}>{t("folder.new")}</button>}
        <button className="plain" type="button" disabled={busy} onClick={onClose}>{t("action.cancel")}</button>
        <button type="button" disabled={busy || loading || !path || (purpose === "clip" && (!clip || !!clip.missing?.length))}
          onClick={() => void choose()}>{t(purpose === "clip" ? "folder.add_clip" : "folder.export_here")}</button>
      </footer>
    </Dialog>
  );
}
