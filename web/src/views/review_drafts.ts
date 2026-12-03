import type { CocReview } from "../api";

type Recovery = { value: CocReview; previous?: readonly CocReview[] };
type Draft = Recovery & { kind: "draft"; base: CocReview };
export type ReviewEdit = Draft | (Recovery & { kind: "updated" });

function sameReview(left: CocReview, right: CocReview): boolean {
  return left.verdict === right.verdict && left.note === right.note
    && left.corrected_coc === right.corrected_coc && left.reviewer === right.reviewer;
}

export function reviewConflict(edit: ReviewEdit | undefined, submitted: CocReview): ReviewEdit {
  if (edit?.kind === "updated") return edit;
  return { kind: "updated", value: edit?.value ?? submitted, ...earlierDrafts(edit?.previous) };
}

export function reviewDraftFor(edit: ReviewEdit | undefined, review: CocReview): ReviewEdit | undefined {
  if (edit?.kind !== "draft" || sameReview(edit.base, review)) return edit;
  return reviewConflict(edit, edit.value);
}

function earlierDrafts(previous: readonly CocReview[] | undefined): { previous?: readonly CocReview[] } {
  return previous?.length ? { previous } : {};
}

export function editReview(edit: ReviewEdit | undefined, saved: CocReview, value: CocReview, restore = false): Draft {
  if (edit?.kind === "draft" && !restore) return { ...edit, value };
  const previous = edit && [edit.value, ...(edit.previous ?? [])].filter((item) => !sameReview(item, value));
  return { kind: "draft", base: saved, value, ...earlierDrafts(previous) };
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
