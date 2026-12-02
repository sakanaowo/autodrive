import type { CocReview } from "../api";

export type ReviewEdit = { kind: "draft"; base: CocReview; value: CocReview } | { kind: "updated" };
const UPDATED: ReviewEdit = { kind: "updated" };

export function reviewDraftFor(edit: ReviewEdit | undefined, review: CocReview) {
  if (edit?.kind !== "draft") return edit;
  const { base } = edit;
  return base.verdict === review.verdict && base.note === review.note
    && base.corrected_coc === review.corrected_coc && base.reviewer === review.reviewer ? edit : UPDATED;
}

export function reconcileReviewDrafts(drafts: ReadonlyMap<string, ReviewEdit>, reviews: Iterable<[string, CocReview]>) {
  let next: Map<string, ReviewEdit> | undefined;
  for (const [key, review] of reviews) {
    const draft = drafts.get(key);
    const edit = reviewDraftFor(draft, review);
    if (edit && edit !== draft) {
      next ??= new Map(drafts);
      next.set(key, edit);
    }
  }
  return next ?? drafts;
}

export function discardReviewDraft(drafts: ReadonlyMap<string, ReviewEdit>, key: string) {
  if (!drafts.has(key)) return drafts;
  const next = new Map(drafts);
  next.delete(key);
  return next;
}
