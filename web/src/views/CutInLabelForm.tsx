import { useEffect, useRef, useState } from "react";
import { getCutInLabels, getJobLog, putCutInLabels, startJob, type CutInLabel } from "../api";

/** One segment as the form holds it: times stay text until saved so a half-typed number is not rewritten. */
interface Row { start: string; enter: string; end: string; cls: string; side: string; moving: boolean; note: string; extra: Record<string, unknown> }

const emptyRow = (): Row => ({ start: "", enter: "", end: "", cls: "car", side: "right", moving: false, note: "", extra: {} });
const fmt = (v: number | null | undefined) => (v == null ? "" : (Math.round(v * 100) / 100).toFixed(2));
const KNOWN = new Set(["start_s", "enter_s", "end_s", "cls", "side", "start_observed", "note"]);
const fromLabel = (l: CutInLabel): Row => ({
  extra: Object.fromEntries(Object.entries(l).filter(([k]) => !KNOWN.has(k))),
  start: fmt(l.start_s), enter: fmt(l.enter_s), end: fmt(l.end_s), cls: l.cls ?? "car", side: l.side ?? "right",
  moving: l.start_observed === false, note: l.note ?? "",
});

function toLabel(r: Row, i: number): CutInLabel {
  const num = (s: string, name: string, required: boolean) => {
    if (s.trim() === "") {
      if (required) throw new Error(`Đoạn ${i + 1}: chưa nhập ${name}`);
      return null;
    }
    const v = Number(s);
    if (!Number.isFinite(v)) throw new Error(`Đoạn ${i + 1}: ${name} không phải số`);
    return v;
  };
  const enter = num(r.enter, "enter", false);
  return {
    ...r.extra, start_s: num(r.start, "start", true) as number, ...(enter == null ? {} : { enter_s: enter }),
    end_s: num(r.end, "end", true) as number, cls: r.cls, side: r.side,
    ...(r.moving ? { start_observed: false } : {}), note: r.note,
  };
}

interface Props {
  runId: string; clip: string;
  /** Current video time (s), the value "lấy t" copies. */
  cursor: number;
  /** Called when the T3e job ends, so the page reloads scores and the human lane. */
  onJobDone?: () => void;
}

/** Form to label the clip's cut-ins by hand: start / enter / end per segment, saved to human_labels/<clip>.yaml. */
export default function CutInLabelForm({ runId, clip, cursor, onJobDone }: Props) {
  const [rows, setRows] = useState<Row[]>([]);
  const [labeled, setLabeled] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [msg, setMsg] = useState<{ kind: "saved" | "error" | "info"; text: string } | null>(null);
  const [dirty, setDirty] = useState(false);
  const [comments, setComments] = useState(false);
  const [tail, setTail] = useState<string[]>([]);
  const [saved, setSaved] = useState(false);
  const [job, setJob] = useState<"idle" | "running" | "done" | "failed">("idle");
  const timer = useRef<number | null>(null);
  const done = useRef(onJobDone);
  done.current = onJobDone;
  const stopPolling = () => { if (timer.current !== null) { window.clearInterval(timer.current); timer.current = null; } };
  useEffect(() => stopPolling, []); // no polling after unmount

  useEffect(() => {
    let live = true;
    setLoaded(false); setMsg(null); setDirty(false); setSaved(false); setJob("idle");
    getCutInLabels(runId, clip)
      .then((r) => { if (live) { setRows(r.labels.map(fromLabel)); setLabeled(r.labeled); setComments(r.has_body_comments); setLoaded(true); } })
      .catch((e: Error) => { if (live) setMsg({ kind: "error", text: `Không tải được nhãn: ${e.message}` }); });
    return () => { live = false; };
  }, [runId, clip]);

  const edit = (i: number, patch: Partial<Row>) => {
    setRows((rs) => rs.map((r, k) => (k === i ? { ...r, ...patch } : r)));
    setDirty(true); setMsg(null);
  };
  const grab = (i: number, key: "start" | "enter" | "end") => edit(i, { [key]: cursor.toFixed(2) });

  const save = () => {
    let labels: CutInLabel[];
    try { labels = rows.map(toLabel); } catch (e) { setMsg({ kind: "error", text: (e as Error).message }); return; }
    putCutInLabels(runId, clip, labels)
      .then((r) => {
        setRows(r.labels.map(fromLabel)); setLabeled(r.labeled); setComments(r.has_body_comments); setDirty(false); setSaved(true);
        setMsg({ kind: "saved", text: `Đã lưu ${r.labels.length} đoạn.` });
      })
      .catch((e: Error) => setMsg({ kind: "error", text: e.message }));
  };

  const runT3e = () => {
    startJob(runId, ["t3e"], true).then((j) => {
      setJob("running"); setMsg(null); setTail([]);
      stopPolling();
      timer.current = window.setInterval(() => {
        getJobLog(j.job_id, 0).then((l) => {
          if (l.status === "running") return;
          stopPolling();
          setJob(l.status === "failed" ? "failed" : "done");
          setTail(l.lines.slice(-8));
          if (l.status !== "failed") done.current?.();
        }).catch(() => undefined);
      }, 1200);
    }).catch((e: Error) => setMsg({ kind: "error", text: e.message }));
  };

  if (!loaded) return <p className={msg?.kind === "error" ? "error" : "muted"}>{msg?.text ?? "Đang tải nhãn..."}</p>;
  return (
    <section className="labelform">
      <h2>Gán nhãn cut-in (người)</h2>
      <p className="muted">
        Tua video tới đúng frame rồi bấm "lấy t". Định nghĩa các mốc: docs/labeling/cut_in.md.
        {labeled ? " Clip đã gán nhãn." : " Clip chưa gán nhãn: lưu với 0 đoạn nghĩa là clip không có cut-in."}
      </p>
      {rows.map((r, i) => (
        <fieldset key={i} className="labelrow">
          <legend>Đoạn cut-in {i + 1}</legend>
          {(["start", "enter", "end"] as const).map((k) => (
            <label key={k}>{k}
              <span className="timefield">
                <input type="number" step="0.01" min="0" value={r[k]} onChange={(e) => edit(i, { [k]: e.target.value })} />
                <button type="button" className="plain" onClick={() => grab(i, k)}>lấy t</button>
              </span>
            </label>
          ))}
          <label>loại xe
            <select value={r.cls} onChange={(e) => edit(i, { cls: e.target.value })}>
              <option value="car">car</option><option value="bus">bus</option><option value="truck">truck</option>
            </select>
          </label>
          <label>vào từ
            <select value={r.side} onChange={(e) => edit(i, { side: e.target.value })}>
              <option value="left">trái</option><option value="right">phải</option>
            </select>
          </label>
          <label className="inline"><input type="checkbox" checked={r.moving} onChange={(e) => edit(i, { moving: e.target.checked })} />
            đã chuyển động khi mới xuất hiện</label>
          <label className="wide">ghi chú
            <input type="text" value={r.note} onChange={(e) => edit(i, { note: e.target.value })} />
          </label>
          <button type="button" className="plain" onClick={() => { setRows((rs) => rs.filter((_, k) => k !== i)); setDirty(true); setMsg(null); }}>Xoá đoạn</button>
        </fieldset>
      ))}
      {comments && <p className="muted">Lưu sẽ ghi lại file: chú thích trong thân file không giữ, bản cũ lưu ở human_labels/.history/</p>}
      <div className="saverow">
        <button type="button" className="plain" onClick={() => { setRows((rs) => [...rs, emptyRow()]); setDirty(true); setMsg(null); }}>+ thêm đoạn</button>
        <button type="button" onClick={save} disabled={!dirty && labeled}>Lưu</button>
        {msg && <span className={msg.kind === "saved" ? "saved" : msg.kind === "error" ? "error" : "muted"}>{msg.text}</span>}
        {dirty && !msg && <span className="muted">Chưa lưu</span>}
      </div>
      {saved && !dirty && (
        <div className="saverow">
          <button type="button" onClick={runT3e} disabled={job === "running"}>Chạy lại T3e</button>
          <span className="muted">
            {job === "idle" && "Tính lại điểm với nhãn vừa lưu (mọi clip của run)."}
            {job === "running" && "T3e đang chạy..."}
            {job === "done" && "T3e xong, điểm và nhãn trên timeline đã được tải lại."}
            {job === "failed" && "T3e lỗi."}
          </span>
          {job === "failed" && <pre className="mono">{tail.join("\n") || "(không có log)"}</pre>}
        </div>
      )}
    </section>
  );
}
