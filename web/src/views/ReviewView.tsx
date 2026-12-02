import { useState } from "react";
import { putReview, type CocItem, type CocReview } from "../api";
import { useCoc } from "../hooks";
import { useT } from "../i18n";
import { CocStatus, Decision, FrameStrip, KeyframeHeading, ScoreTable, Sentence } from "./CocView";
import type { StepViewProps } from "./common";

const REVIEWER_KEY = "tagdrive.reviewer";
const VERDICTS = ["pending", "ok", "wrong", "unsure"] as const;

function savedReviewer(): string {
  try { return localStorage.getItem(REVIEWER_KEY) ?? ""; } catch { return ""; }
}

function rememberReviewer(name: string) {
  try { localStorage.setItem(REVIEWER_KEY, name); } catch { /* Storage may be unavailable. */ }
}

type Save = { kind: "idle" } | { kind: "saving" } | { kind: "saved" } | { kind: "error"; msg: string };

function ReviewCard({ runId, item, onSaved }: { runId: string; item: CocItem; onSaved?: () => void }) {
  const t = useT();
  const [form, setForm] = useState<CocReview>(() => ({ ...item.review, reviewer: item.review.reviewer || savedReviewer() }));
  const [save, setSave] = useState<Save>({ kind: "idle" });
  const set = (patch: Partial<CocReview>) => { setForm((form) => ({ ...form, ...patch })); setSave({ kind: "idle" }); };

  const onSave = async () => {
    setSave({ kind: "saving" });
    try {
      await putReview(runId, item, form);
      if (form.reviewer) rememberReviewer(form.reviewer);
      setSave({ kind: "saved" });
      onSaved?.();
    } catch (error) {
      setSave({ kind: "error", msg: (error as Error).message });
    }
  };

  return (
    <div className="coccard review-card">
      <KeyframeHeading item={item} />
      <Sentence item={item} showCorrection={false} />
      <FrameStrip runId={runId} item={item} w={240} />
      <Decision item={item} />
      <details><summary>{t("data.coc_scores")}</summary><ScoreTable item={item} /></details>
      <fieldset className="reviewform" disabled={save.kind === "saving"}>
        <label>{t("panel.result")}
          <select value={form.verdict ?? "pending"} onChange={(event) => {
            const verdict = event.target.value;
            set({ verdict: verdict === "pending" ? null : verdict as CocReview["verdict"] });
          }}>
            {VERDICTS.map((verdict) => <option key={verdict} value={verdict}>{t(`data.review.${verdict}`)}</option>)}
          </select>
        </label>
        <label>{t("data.review.reviewer")}
          <input value={form.reviewer ?? ""} onChange={(event) => set({ reviewer: event.target.value })} />
        </label>
        <label className="wide">{t("data.note")}
          <textarea rows={2} value={form.note} onChange={(event) => set({ note: event.target.value })} />
        </label>
        <label className="wide">{t("data.review.correction")}
          <textarea rows={2} value={form.corrected_coc} onChange={(event) => set({ corrected_coc: event.target.value })} />
        </label>
        <div className="wide saverow" aria-live="polite">
          <button type="button" onClick={onSave}>{t("data.save")}</button>
          {save.kind === "saving" && <span className="muted">{t("data.saving")}</span>}
          {save.kind === "saved" && <span className="saved">{t("data.saved")}</span>}
          {save.kind === "error" && <span className="error">{t("data.review.error", { error: save.msg })}</span>}
        </div>
      </fieldset>
    </div>
  );
}

export default function ReviewView({ runId, revision, onSaved }: StepViewProps) {
  const { data: items, error } = useCoc(runId, revision);
  if (!items?.length) return <CocStatus error={error} loading={!items} />;
  return (
    <section className="view">
      {items.map((item) => <ReviewCard key={`${item.clip_id}/${item.t_us}`} runId={runId} item={item} onSaved={onSaved} />)}
    </section>
  );
}
