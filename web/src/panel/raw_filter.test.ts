// @ts-expect-error Node's test types are not part of the browser project.
import assert from "node:assert/strict";
// @ts-expect-error Node's test types are not part of the browser project.
import test from "node:test";
// @ts-expect-error Node imports TypeScript directly.
import { rawClipFilter } from "./raw_filter.ts";

test("keep an existing clip filter and reset a removed clip to all clips", () => {
  assert.equal(rawClipFilter("clip_b", ["clip_c", "clip_b"]), "clip_b");
  assert.equal(rawClipFilter("clip_b", ["clip_c"]), "");
  assert.equal(rawClipFilter("clip_b", []), "");
  assert.equal(rawClipFilter("", ["clip_b"]), "");
});
