import { useEffect, useState } from "react";
import { putReview, type CocItem, type CocReview } from "../api";
import { useCoc } from "../hooks";
import { useT } from "../i18n";
import { Decision, FrameStrip, KeyframeBrowser, ScoreExplanations, ScoreTable, Sentence } from "./CocView";
import { keyframeKey } from "./coc_data";
import type { StepViewProps } from "./common";
import { discardReviewDraft, reconcileReviewDrafts, reviewDraftFor, type ReviewEdit } from "./review_drafts";

const REVIEWER_KEY = "tagdrive.reviewer";
const VERDICTS = ["pending", "ok", "wrong", "unsure"] as const;

function savedReviewer(): string {
  try { return localStorage.getItem(REVIEWER_KEY) ?? ""; } catch { return ""; }
}

function rememberReviewer(name: string) {
  try { localStorage.setItem(REVIEWER_KEY, name); } catch { /* Storage may be unavailable. */ }
}

type Save = { kind: "idle" } | { kind: "saving" } | { kind: "saved" } | { kind: "error"; msg: string };
type SaveResult = Awaited<ReturnType<typeof putReview>>;

function ReviewCard({ runId, item, edit, onDraft, onSaving, onResult }: {
  runId: string; item: CocItem; edit?: ReviewEdit; onDraft: (draft: CocReview) => void;
  onSaving: (saving: boolean) => void; onResult: (result: SaveResult) => void;
}) {
  const t = useT();
  const form = edit?.kind === "draft" ? edit.value : { ...item.review, reviewer: item.review.reviewer || savedReviewer() };
  const [save, setSave] = useState<Save>({ kind: "idle" });
  const set = (patch: Partial<CocReview>) => { onDraft({ ...form, ...patch }); setSave({ kind: "idle" }); };

  const onSave = async () => {
    onSaving(true);
    setSave({ kind: "saving" });
    try {
      const result = await putReview(runId, item, form, edit?.kind === "draft" ? edit.base : item.review);
      if (result.kind === "saved" && form.reviewer) rememberReviewer(form.reviewer);
      setSave({ kind: result.kind === "saved" ? "saved" : "idle" });
      onResult(result);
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
            {edit?.kind === "updated" && <span className="muted">{t("data.review.updated")}</span>}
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

export default function ReviewView({ runId, revision = 0, itemKey, onSelectItem, onSaved }: StepViewProps) {
  const [drafts, setDrafts] = useState<ReadonlyMap<string, ReviewEdit>>(() => new Map());
  const [saving, setSaving] = useState(false);
  const [reload, setReload] = useState(0);
  const { data: items, error, updateData } = useCoc(runId, revision + reload);

  useEffect(() => {
    if (items) setDrafts((current) => reconcileReviewDrafts(current, items.map((item) => [keyframeKey(item), item.review])));
  }, [items]);

  function applyResult(key: string, result: SaveResult) {
    setDrafts((current) => result.kind === "saved"
      ? discardReviewDraft(current, key)
      : new Map(current).set(key, { kind: "updated" }));
    updateData((items) => items.map((item) => keyframeKey(item) === key ? { ...item, review: result.review } : item));
    setReload((revision) => revision + 1);
    if (result.kind === "saved") onSaved?.();
  }

  return (
    <KeyframeBrowser items={items} error={error} itemKey={itemKey} onSelectItem={onSelectItem} disabled={saving}>{(item) => {
      const key = keyframeKey(item);
      const edit = reviewDraftFor(drafts.get(key), item.review);
      return <ReviewCard key={key} runId={runId} item={item} edit={edit} onSaving={setSaving}
        onResult={(result) => applyResult(key, result)}
        onDraft={(value) => setDrafts((current) => new Map(current).set(key, {
          kind: "draft", base: edit?.kind === "draft" ? edit.base : item.review, value,
        }))} />;
    }}</KeyframeBrowser>
  );
}
