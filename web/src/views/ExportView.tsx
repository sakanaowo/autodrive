import { useEffect, useState } from "react";
import { useT } from "../i18n";
import { useDataFormatting } from "./common";
import { clipLabel, exportSamples, getSamples, type ExportResult, type SampleList } from "../api";

type Pick = "all" | "n" | "ids";

interface Props {
  runId: string;
  initialPhase: 1 | 2;
  revision?: number;
  jobBusy?: boolean;
  onExported?: () => void;
}

/** Pack the samples of a phase into a self-contained folder. */
export default function ExportView({ runId, initialPhase, revision, jobBusy, onExported }: Props) {
  const t = useT();
  const format = useDataFormatting();
  const [phase, setPhase] = useState<0 | 1 | 2>(initialPhase);
  const [pick, setPick] = useState<Pick>("all");
  const [n, setN] = useState(4);
  const [checked, setChecked] = useState<Set<string>>(new Set());
  const [list, setList] = useState<SampleList | null>(null);
  const [error, setError] = useState<Error & { status?: number }>();
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ExportResult | null>(null);

  useEffect(() => {
    setList(null);
    setError(undefined);
    if (phase === 0) return;
    let live = true;
    getSamples(runId, phase).then((samples) => {
      if (!live) return;
      setList(samples);
      const ids = new Set(samples.items.map(({ id }) => id));
      setChecked((previous) => new Set([...previous].filter((id) => ids.has(id))));
    }).catch((error: Error) => { if (live) setError(error); });
    return () => { live = false; };
  }, [runId, phase, revision]);

  const count = list?.count ?? 0;
  const body = pick === "all" ? { phase } : pick === "n" ? { phase, n } : { phase, ids: [...checked] };
  const disabledReason = busy ? t("data.export.in_progress") : jobBusy ? t("job.busy")
    : !list ? t(error ? "panel.no_result" : "panel.loading")
    : pick === "n" && !(Number.isInteger(n) && n >= 1 && n <= count) ? t("data.export.invalid_count", { count })
    : pick === "ids" && checked.size === 0 ? t("data.export.choose_samples") : undefined;

  const run = async () => {
    if (disabledReason) return;
    setBusy(true);
    setError(undefined);
    setResult(null);
    try {
      setResult(await exportSamples(runId, body));
      onExported?.();
    } catch (error) {
      setError(error as Error);
    } finally {
      setBusy(false);
    }
  };
  const toggle = (id: string) => setChecked((s) => { const x = new Set(s); if (x.has(id)) x.delete(id); else x.add(id); return x; });

  return (
    <section className="view">
      <h3>{t("data.export.title")}</h3>
      <p>{t("data.export.help", { dataset: "dataset.json", samples: "samples.jsonl", arrays: "arrays/" })}</p>
      <div className="actions">
        <label>{t("data.export.phase")}{" "}
          <select value={phase} disabled={busy} onChange={(event) => {
            setPhase(Number(event.target.value) as 0 | 1 | 2);
            setChecked(new Set());
            setResult(null);
          }}>
            <option value={0}>0</option><option value={1}>1</option><option value={2}>2</option>
          </select>
        </label>
      </div>
      {phase === 0 && <p className="muted">{t("data.export.no_phase_zero")}</p>}
      {phase !== 0 && (
        <>
          <div className="actions">
            <label><input type="radio" name="sample_selection" checked={pick === "all"} onChange={() => setPick("all")} /> {t("data.export.all")}{list ? ` (${format(count, "count")})` : ""}</label>
            <label><input type="radio" name="sample_selection" checked={pick === "n"} onChange={() => setPick("n")} /> {t("data.export.even")}{" "}
              <input type="number" min={1} max={count || undefined} value={n} disabled={pick !== "n"}
                onChange={(e) => setN(Number(e.target.value))} style={{ width: 70 }} /></label>
            <label><input type="radio" name="sample_selection" checked={pick === "ids"} onChange={() => setPick("ids")} /> {t("data.export.manual")}{pick === "ids" ? ` (${format(checked.size, "count")})` : ""}</label>
          </div>
          {pick === "ids" && list && (
            <table className="grid">
              <thead><tr><th /><th>{t("data.clip")}</th><th>t0 (s)</th>{phase === 2 && <th>{t("data.export.source")}</th>}</tr></thead>
              <tbody>
                {list.items.map((it) => (
                  <tr key={it.id}>
                    <td><input type="checkbox" checked={checked.has(it.id)} onChange={() => toggle(it.id)} /></td>
                    <td title={it.clip_id}>{clipLabel(it.clip_id)}</td>
                    <td>{format(it.t0_s)}</td>
                    {phase === 2 && <td>{it.cot_source ?? "–"}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <div className="actions"><button className="plain" type="button" disabled={!!disabledReason} title={disabledReason} onClick={run}>
            {t(busy ? "data.export.in_progress" : "action.export")}
          </button></div>
        </>
      )}
      {error && (error.status === 404
        ? <p className="muted">{t("data.export.no_samples", { phase, step: phase === 1 ? "P1.1" : "P2.5" })}</p>
        : <p className="error" role="alert">{t("data.export.error", { error: error.message })}</p>)}
      {result && (
        <div>
          <p>{t("data.export.finished", { count: format(result.count, "count") })} <code>{result.out_dir}</code></p>
          <p className="muted">{t("data.export.read")} <code>Phase1Collator</code> · {t("data.export.see")} <code>docs/training_handoff.md</code></p>
        </div>
      )}
    </section>
  );
}
