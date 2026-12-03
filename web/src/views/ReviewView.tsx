import { useEffect, useState } from "react";
import { putReview, type CocItem, type CocReview } from "../api";
import { useCoc } from "../hooks";
import { useT } from "../i18n";
import { Decision, FrameStrip, KeyframeBrowser, ScoreExplanations, ScoreTable, Sentence } from "./CocView";
import { keyframeKey } from "./coc_data";
import type { StepViewProps } from "./common";
import { discardReviewDraft, editReview, reconcileReviewDrafts, reviewConflict, reviewDraftFor, type ReviewEdit } from "./review_drafts";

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

function ReviewSnapshot({ value, disabled, onRestore }: {
  value: CocReview; disabled: boolean; onRestore: (value: CocReview) => void;
}) {
  const t = useT();
  return (
    <>
      <dl>
        <dt>{t("panel.result")}</dt><dd>{t(`data.review.${value.verdict ?? "pending"}`)}</dd>
        <dt>{t("data.review.reviewer")}</dt><dd>{value.reviewer || "—"}</dd>
        <dt>{t("data.note")}</dt><dd>{value.note || "—"}</dd>
        <dt>{t("data.review.correction")}</dt><dd>{value.corrected_coc || "—"}</dd>
      </dl>
      <button type="button" className="plain" disabled={disabled}
        onClick={() => onRestore(value)}>{t("data.review.restore_draft")}</button>
    </>
  );
}

function ReviewCard({ runId, item, edit, onDraft, onSaving, onResult }: {
  runId: string; item: CocItem; edit?: ReviewEdit; onDraft: (draft: CocReview, restore?: boolean) => void;
  onSaving: (saving: boolean) => void; onResult: (result: SaveResult, submitted: CocReview) => void;
}) {
  const t = useT();
  const form = edit?.kind === "draft" ? edit.value
    : edit?.kind === "updated" ? item.review
    : { ...item.review, reviewer: item.review.reviewer || savedReviewer() };
  const [latest, ...earlier] = edit?.kind === "updated" ? [edit.value, ...(edit.previous ?? [])] : edit?.previous ?? [];
  const [save, setSave] = useState<Save>({ kind: "idle" });
  const set = (patch: Partial<CocReview>) => { onDraft({ ...form, ...patch }); setSave({ kind: "idle" }); };
  const restore = (value: CocReview) => {
    onDraft(value, true);
    setSave({ kind: "idle" });
  };

  const onSave = async () => {
    onSaving(true);
    setSave({ kind: "saving" });
    try {
      const result = await putReview(runId, item, form, edit?.kind === "draft" ? edit.base : item.review);
      if (result.kind === "saved" && form.reviewer) rememberReviewer(form.reviewer);
      setSave({ kind: result.kind === "saved" ? "saved" : "idle" });
      onResult(result, form);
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
        <section className="data-block">
          <h4>{t("data.coc_scores")}</h4>
          <ScoreTable item={item} /><ScoreExplanations item={item} />
        </section>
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
        {latest && (
          <details className="data-disclosure review-recovery">
            <summary>{t("data.review.your_draft")}</summary>
            <ReviewSnapshot value={latest} disabled={save.kind === "saving"} onRestore={restore} />
            {earlier.map((value, index) => (
              <details className="data-disclosure" key={index}>
                <summary>{t("data.review.earlier_draft", { number: index + 1 })}</summary>
                <ReviewSnapshot value={value} disabled={save.kind === "saving"} onRestore={restore} />
              </details>
            ))}
          </details>
        )}
      </section>
      <Decision item={item} />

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

  function applyResult(key: string, result: SaveResult, submitted: CocReview) {
    setDrafts((current) => result.kind === "saved"
      ? discardReviewDraft(current, key)
      : new Map(current).set(key, reviewConflict(current.get(key), submitted)));
    updateData((items) => items.map((item) => keyframeKey(item) === key ? { ...item, review: result.review } : item));
    setReload((revision) => revision + 1);
    if (result.kind === "saved") onSaved?.();
  }

  return (
    <KeyframeBrowser items={items} error={error} itemKey={itemKey} onSelectItem={onSelectItem} disabled={saving}>{(item) => {
      const key = keyframeKey(item);
      const edit = reviewDraftFor(drafts.get(key), item.review);
      return <ReviewCard key={key} runId={runId} item={item} edit={edit} onSaving={setSaving}
        onResult={(result, submitted) => applyResult(key, result, submitted)}
        onDraft={(value, restore) => setDrafts((current) =>
          new Map(current).set(key, editReview(edit, item.review, value, restore)))} />;
    }}</KeyframeBrowser>
  );
}
