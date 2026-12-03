// @ts-expect-error Node test types are outside the browser project.
import assert from "node:assert/strict";
// @ts-expect-error Node test types are outside the browser project.
import { test } from "node:test";
// @ts-expect-error Node imports TypeScript directly.
import { runLabel } from "./run_display.ts";

const count = (n: number) => `${n} clip`;

test("run labels show the date, clip count, and optional batch suffix", () => {
  assert.equal(runLabel("2026-11-26_smoke", 2, count), "26/11 · 2 clip");
  assert.equal(runLabel("2026-12-02_full_c", 1, count), "02/12 · 1 clip_c");
  assert.equal(runLabel("2026-12-02_full", undefined, count), "02/12");
});
