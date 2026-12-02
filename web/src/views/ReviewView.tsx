import { useState } from "react";
import { putReview, type CocItem, type CocReview } from "../api";
import { useT } from "../i18n";
import { Decision, FrameStrip, KeyframeBrowser, ScoreExplanations, ScoreTable, Sentence } from "./CocView";
import { keyframeKey } from "./coc_data";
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

function ReviewCard({ runId, item, draft, onDraft, onSaving, onSaved }: {
  runId: string; item: CocItem; draft?: CocReview; onDraft: (draft: CocReview) => void;
  onSaving: (saving: boolean) => void; onSaved?: () => void;
}) {
  const t = useT();
  const form = draft ?? { ...item.review, reviewer: item.review.reviewer || savedReviewer() };
  const [save, setSave] = useState<Save>({ kind: "idle" });
  const set = (patch: Partial<CocReview>) => { onDraft({ ...form, ...patch }); setSave({ kind: "idle" }); };

  const onSave = async () => {
    onSaving(true);
    setSave({ kind: "saving" });
    try {
      await putReview(runId, item, form);
      if (form.reviewer) rememberReviewer(form.reviewer);
      setSave({ kind: "saved" });
      onSaved?.();
    } catch (error) {
      setSave({ kind: "error", msg: (error as Error).message });
    } finally {
      onSaving(false);
    }
  };

  return (
    <div className="view review-card">
      <FrameStrip runId={runId} item={item} />
      <section className="data-block">
        <h3>{t("data.review.title")}</h3>
        <Sentence item={item} />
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
      </section>
      <Decision item={item} />
      <details className="data-disclosure"><summary>{t("data.coc_scores")}</summary>
        <ScoreTable item={item} /><ScoreExplanations item={item} />
      </details>
    </div>
  );
}

export default function ReviewView({ runId, revision, onSaved }: StepViewProps) {
  const [drafts, setDrafts] = useState<Record<string, CocReview>>({});
  const [saving, setSaving] = useState(false);
  return (
    <KeyframeBrowser runId={runId} revision={revision} disabled={saving}>{(item) => {
      const key = keyframeKey(item);
      return <ReviewCard key={key} runId={runId} item={item} draft={drafts[key]} onSaving={setSaving} onSaved={onSaved}
        onDraft={(draft) => setDrafts((current) => ({ ...current, [key]: draft }))} />;
    }}</KeyframeBrowser>
  );
}
