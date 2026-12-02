// @ts-expect-error Node's test types are not part of the browser project.
import assert from "node:assert/strict";
// @ts-expect-error Node's test types are not part of the browser project.
import test from "node:test";
// @ts-expect-error Node 26 imports the TypeScript file directly.
import { discardReviewDraft, reconcileReviewDrafts, reviewDraftFor, editReview, type ReviewEdit } from "./review_drafts.ts";

const baseline = { verdict: null, note: "", corrected_coc: "", reviewer: null };
const input = { ...baseline, note: "Unsaved edit" };
const draft: ReviewEdit = { kind: "draft", base: baseline, value: input };

test("a refreshed object with the same fields retains the draft and its original base", () => {
  assert.equal(reviewDraftFor(draft, { ...baseline }), draft);
  for (const change of [
    { note: "Saved elsewhere" }, { verdict: "ok" }, { corrected_coc: "Corrected" }, { reviewer: "Another reviewer" },
  ] as const) {
    assert.deepEqual(reviewDraftFor(draft, { ...baseline, ...change }), { kind: "updated", value: input });
  }
});

test("reconciling a changed keyframe retains its draft for recovery while keeping drafts for other keyframes", () => {
  const stale = new Map<string, ReviewEdit>([["clip/1", draft], ["clip/2", draft]]);
  const fresh = reconcileReviewDrafts(stale, [
    ["clip/1", { ...baseline, note: "Saved elsewhere" }], ["clip/2", { ...baseline }],
  ]);
  assert.deepEqual(fresh.get("clip/1"), { kind: "updated", value: input });
  assert.equal(fresh.get("clip/2"), draft);
  assert.equal(stale.get("clip/1"), draft);
  assert.deepEqual([...discardReviewDraft(fresh, "clip/2")], [["clip/1", { kind: "updated", value: input }]]);
});

test("recovering the draft uses the latest file entry for the next save", () => {
  const saved = { ...baseline, note: "Saved elsewhere" };
  const updated = reviewDraftFor(draft, saved);
  const typed = editReview(updated, saved, { ...saved, note: "Another edit" });
  assert.equal(typed.kind, "draft");
  assert.deepEqual(typed.previous, input);
  const restored = editReview(updated, saved, input, true);
  assert.equal(restored.base, saved);
  assert.equal(restored.value, input);
  assert.equal(restored.previous, undefined);
});
