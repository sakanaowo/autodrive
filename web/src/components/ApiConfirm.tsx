import { useEffect, useState, type ReactNode } from "react";
import { clipLabel, getEstimate, getRun, startApiJob, type Estimate, type Job } from "../api";
import { useT } from "../i18n";
import { useDataFormatting } from "../views/common";
import ConfirmDialog from "./ConfirmDialog";

interface Props {
  runId: string;
  disabledReason?: string;
  hasOutput: boolean;
  dataRevision?: number;
  onStarted: (job: Job) => void;
  children: (action: ReactNode, details: ReactNode) => ReactNode;
}

/** Both paid steps use the v1 estimate and confirmed total. */
export default function ApiConfirm({ runId, disabledReason, hasOutput, dataRevision, onStarted, children }: Props) {
  const t = useT();
  const format = useDataFormatting();
  const [hasKey, setHasKey] = useState<boolean>();
  const [keyError, setKeyError] = useState(false);
  const [estimate, setEstimate] = useState<Estimate>();
  const [pending, setPending] = useState<"estimate" | "call">();
  const [confirm, setConfirm] = useState(false);
  const [error, setError] = useState<string>();

  useEffect(() => {
    let live = true;
    getRun(runId).then((run) => {
      if (live) setHasKey(run.has_api_key);
    }).catch(() => {
      if (live) setKeyError(true);
    });
    return () => { live = false; };
  }, [runId]);

  useEffect(() => { setEstimate(undefined); setConfirm(false); }, [dataRevision]);

  const usd = (amount: number | null) => amount === null ? t("api.unknown_cost") : `$${amount.toFixed(2)}`;
  const total = estimate?.total_usd ?? null;
  const known = total !== null && !!estimate?.rows.every((row) => row.cost_usd !== null);
  const waitReason = pending === "estimate" ? t("api.estimating") : pending === "call" ? t("job.starting") : disabledReason;
  const callReason = waitReason ?? (!known ? t("api.unknown_cost")
    : keyError ? t("api.key_unavailable")
    : hasKey === undefined ? t("panel.loading") : !hasKey ? t("api.no_key") : undefined);

  async function requestEstimate() {
    if (waitReason) return;
    setPending("estimate");
    setError(undefined);
    setEstimate(undefined);
    try {
      setEstimate(await getEstimate(runId));
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setPending(undefined);
    }
  }

  async function callApi() {
    if (callReason || total === null) return;
    setPending("call");
    setError(undefined);
    try {
      const job = await startApiJob(runId, ["p2.2", "p2.3"], total, hasOutput);
      setEstimate(undefined);
      onStarted(job);
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setPending(undefined);
    }
  }

  const action = estimate ? (
    <button className="node-action" type="button" disabled={!!callReason} title={callReason} onClick={() => { if (hasOutput) setConfirm(true); else void callApi(); }}>
      {known ? t("api.call_with_cost", { cost: usd(total) }) : t("action.call_api")}
    </button>
  ) : (
    <button className="node-action" type="button" disabled={!!waitReason} title={waitReason} onClick={requestEstimate}>
      {t(pending === "estimate" ? "api.estimating" : "action.estimate")}
    </button>
  );

  const details = (estimate || error) && (
    <section className="apiconfirm" aria-label={t("action.estimate")}>
      {error && <p className="error" role="alert">{t("api.request_error", { error })}</p>}
      {estimate && (
        <>
          <p className="muted">{t("api.disclosure")}</p>
          {callReason && <p className="muted">{callReason}</p>}
          <div className="data-table-scroll">
            <table className="grid estimate">
              <thead>
                <tr>
                  <th>{t("data.clip")}</th><th>{t("api.time")}</th><th>{t("api.images")}</th>
                  <th>{t("api.input_tokens")}</th><th>{t("api.output_tokens")}</th><th>{t("api.cost")}</th>
                </tr>
              </thead>
              <tbody>
                {estimate.rows.map((row) => (
                  <tr key={`${row.clip_id}-${row.t_us}`}>
                    <td title={row.clip_id}>{clipLabel(row.clip_id)}</td>
                    <td>{format(row.t_us / 1e6)}</td><td>{format(row.images)}</td>
                    <td>{format(row.input_tokens)}</td><td>{format(row.output_tokens)}</td><td>{usd(row.cost_usd)}</td>
                  </tr>
                ))}
              </tbody>
              <tfoot><tr><th colSpan={5}>{t("api.total")}</th><td><strong>{usd(total)}</strong></td></tr></tfoot>
            </table>
          </div>
          <div className="actions">
            <button className="plain" type="button" disabled={!!waitReason} title={waitReason} onClick={requestEstimate}>
              {t("api.reestimate")}
            </button>
          </div>
        </>
      )}
    </section>
  );

  return (
    <>
      {children(action, details)}
      {confirm && (
        <ConfirmDialog title={t("api.confirm_title")} message={t("api.confirm_overwrite")}
          confirmLabel={t("action.call_api")} onClose={() => setConfirm(false)}
          onConfirm={() => { setConfirm(false); void callApi(); }} />
      )}
    </>
  );
}
