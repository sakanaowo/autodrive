import { useEffect, useRef, useState } from "react";
import { useT } from "../i18n";
import { getCutInLabels, getJobLog, putCutInLabels, startJob, type CutInLabel } from "../api";

/** One segment as the form holds it: times stay text until saved so a half-typed number is not rewritten. */
interface Row { start: string; enter: string; end: string; cls: string; side: string; moving: boolean; note: string; extra: Record<string, unknown> }
const TIME_FIELDS = ["start", "enter", "end"] as const;
type TimeField = typeof TIME_FIELDS[number];
type Message =
  | { kind: "saved"; count: number }
  | { kind: "error"; operation: "load" | "save"; error: string }
  | { kind: "invalid"; number: number; field: TimeField; missing: boolean };

const emptyRow = (): Row => ({ start: "", enter: "", end: "", cls: "car", side: "right", moving: false, note: "", extra: {} });
const fmt = (v: number | null | undefined) => (v == null ? "" : (Math.round(v * 100) / 100).toFixed(2));
const KNOWN = new Set(["start_s", "enter_s", "end_s", "cls", "side", "start_observed", "note"]);
const fromLabel = (l: CutInLabel): Row => ({
  extra: Object.fromEntries(Object.entries(l).filter(([k]) => !KNOWN.has(k))),
  start: fmt(l.start_s), enter: fmt(l.enter_s), end: fmt(l.end_s), cls: l.cls ?? "car", side: l.side ?? "right",
  moving: l.start_observed === false, note: l.note ?? "",
});

function toLabel(r: Row): CutInLabel {
  return {
    ...r.extra, start_s: Number(r.start), ...(r.enter.trim() ? { enter_s: Number(r.enter) } : {}),
    end_s: Number(r.end), cls: r.cls, side: r.side,
    ...(r.moving ? { start_observed: false } : {}), note: r.note,
  };
}

interface Props {
  runId: string; clip: string;
  /** Current video time (s), the time copied by the form. */
  cursor: number;
  /** Called when the T3e job ends, so the page reloads scores and the human lane. */
  onJobDone?: () => void;
  onSaved?: () => void;
}

/** Form to label the clip's cut-ins by hand: start / enter / end per segment, saved to human_labels/<clip>.yaml. */
export default function CutInLabelForm({ runId, clip, cursor, onJobDone, onSaved }: Props) {
  const t = useT();
  const [rows, setRows] = useState<Row[]>([]);
  const [labeled, setLabeled] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [msg, setMsg] = useState<Message | null>(null);
  const [dirty, setDirty] = useState(false);
  const [comments, setComments] = useState(false);
  const [tail, setTail] = useState<string[]>([]);
  const [saved, setSaved] = useState(false);
  const [saving, setSaving] = useState(false);
  const mounted = useRef(false);
  const [job, setJob] = useState<"idle" | "running" | "done" | "failed">("idle");
  const timer = useRef<number | null>(null);
  const done = useRef(onJobDone);
  done.current = onJobDone;
  const stopPolling = () => { if (timer.current !== null) { window.clearInterval(timer.current); timer.current = null; } };
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; stopPolling(); };
  }, []);

  useEffect(() => {
    let live = true;
    setLoaded(false); setMsg(null); setDirty(false); setSaved(false); setJob("idle");
    getCutInLabels(runId, clip)
      .then((r) => { if (live) { setRows(r.labels.map(fromLabel)); setLabeled(r.labeled); setComments(r.has_body_comments); setLoaded(true); } })
      .catch((e: Error) => { if (live) setMsg({ kind: "error", operation: "load", error: e.message }); });
    return () => { live = false; };
  }, [runId, clip]);

  const edit = (i: number, patch: Partial<Row>) => {
    setRows((rs) => rs.map((r, k) => (k === i ? { ...r, ...patch } : r)));
    setDirty(true); setMsg(null);
  };
  const grab = (i: number, key: TimeField) => edit(i, { [key]: cursor.toFixed(2) });

  const save = () => {
    for (const [index, row] of rows.entries()) {
      const field = TIME_FIELDS.find((key) =>
        row[key].trim() ? !Number.isFinite(Number(row[key])) : key !== "enter");
      if (field) {
        setMsg({ kind: "invalid", number: index + 1, field, missing: !row[field].trim() });
        return;
      }
    }

    setSaving(true);
    setMsg(null);
    putCutInLabels(runId, clip, rows.map(toLabel))
      .then((r) => {
        setRows(r.labels.map(fromLabel)); setLabeled(r.labeled); setComments(r.has_body_comments); setDirty(false); setSaved(true);
        setMsg({ kind: "saved", count: r.labels.length });
        onSaved?.();
      })
      .catch((e: Error) => setMsg({ kind: "error", operation: "save", error: e.message }))
      .finally(() => setSaving(false));
  };

  const runT3e = () => {
    setJob("running"); setMsg(null); setTail([]);
    startJob(runId, ["t3e"], true).then((j) => {
      if (!mounted.current) return;
      stopPolling();
      timer.current = window.setInterval(() => {
        getJobLog(j.job_id, 0).then((l) => {
          if (!mounted.current || l.status === "running") return;
          stopPolling();
          setJob(l.status === "failed" ? "failed" : "done");
          setTail(l.lines.slice(-8));
          if (l.status !== "failed") done.current?.();
        }).catch(() => undefined);
      }, 1200);
    }).catch((e: Error) => {
      setJob("failed");
      setTail([e.message]);
    });
  };

  let message: string | undefined;
  if (msg?.kind === "saved") message = t("data.label.saved", { count: msg.count });
  else if (msg?.kind === "error") message = t(`data.label.${msg.operation}_error`, { error: msg.error });
  else if (msg?.kind === "invalid") {
    message = t(msg.missing ? "data.label.missing" : "data.label.number", {
      number: msg.number, field: t(`data.${msg.field}`),
    });
  }

  if (!loaded) return <p className={message ? "error" : "muted"}>{message ?? t("panel.loading")}</p>;
  return (
    <section className="labelform">
      <h3>{t("data.label.heading")}</h3>
      {!labeled && <p className="muted">{t("data.label.empty")}</p>}
      {rows.map((r, i) => (
        <fieldset key={i} className="labelrow" disabled={saving}>
          <legend>{t("data.label.segment", { number: i + 1 })}</legend>
          {TIME_FIELDS.map((k) => (
            <label key={k}>{t(`data.${k}`)}
              <span className="timefield">
                <input type="number" step="0.01" min="0" value={r[k]} onChange={(e) => edit(i, { [k]: e.target.value })} />
                <button type="button" className="plain" title={t("data.label.grab_time")} onClick={() => grab(i, k)}>{t("data.label.grab")}</button>
              </span>
            </label>
          ))}
          <label>{t("data.label.vehicle")}
            <select value={r.cls} onChange={(e) => edit(i, { cls: e.target.value })}>
              {["car", "bus", "truck"].map((vehicle) => <option value={vehicle} key={vehicle}>{t(`data.label.vehicle.${vehicle}`)}</option>)}
            </select>
          </label>
          <label>{t("data.side")}
            <select value={r.side} onChange={(e) => edit(i, { side: e.target.value })}>
              <option value="left">{t("data.side.left")}</option><option value="right">{t("data.side.right")}</option>
            </select>
          </label>
          <label className="inline"><input type="checkbox" checked={r.moving} onChange={(e) => edit(i, { moving: e.target.checked })} />
            {t("data.label.moving")}</label>
          <label className="wide">{t("data.note")}
            <input type="text" value={r.note} onChange={(e) => edit(i, { note: e.target.value })} />
          </label>
          <button type="button" className="plain" onClick={() => { setRows((rs) => rs.filter((_, k) => k !== i)); setDirty(true); setMsg(null); }}>{t("data.label.remove")}</button>
        </fieldset>
      ))}
      {comments && <p className="muted">{t("data.label.backup", { path: "human_labels/.history/" })}</p>}
      <div className="saverow">
        <button type="button" className="plain" disabled={saving} onClick={() => { setRows((rs) => [...rs, emptyRow()]); setDirty(true); setMsg(null); }}>{t("data.label.add")}</button>
        <button type="button" onClick={save} disabled={saving || (!dirty && labeled)}>{t(saving ? "data.saving" : "data.save")}</button>
        {message && <span className={msg?.kind === "saved" ? "saved" : "error"} role="status">{message}</span>}
        {dirty && !saving && !msg && <span className="muted">{t("data.label.unsaved")}</span>}
      </div>
      {saved && !dirty && (
        <div className="saverow">
          <button type="button" onClick={runT3e} disabled={job === "running"}>{t("data.label.rerun")}</button>
          <span className="muted">
            {job === "running" && t("data.label.rerun_running")}
            {job === "done" && t("data.label.rerun_done")}
            {job === "failed" && t("data.label.rerun_error")}
          </span>
          {job === "failed" && <pre className="mono">{tail.join("\n") || t("technical.no_log")}</pre>}
        </div>
      )}
    </section>
  );
}
