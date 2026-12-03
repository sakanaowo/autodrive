// @ts-expect-error Node's test types are not part of the browser project.
import assert from "node:assert/strict";
// @ts-expect-error Node's test types are not part of the browser project.
import test from "node:test";
// @ts-expect-error Node 26 imports the TypeScript file directly.
import { hashWith, parseHash } from "../routing.ts";

test("item keys survive a tab change, including sample slashes and escaped characters", () => {
  const base = "#/run/2026-12-01_smoke?node=P2.5&tab=data&clip=clip_a&t=2.20";
  const hash = hashWith(base, { key: "clip_a & b/2200001" });
  assert.match(hash, /key=clip_a\+%26\+b%2F2200001/);
  const technical = parseHash(hashWith(hash, { tab: "technical" }));
  assert.deepEqual(technical, {
    runId: "2026-12-01_smoke", node: "P2.5", tab: "technical", clip: "clip_a", t: "2.20",
    key: "clip_a & b/2200001",
  });
  assert.equal(parseHash(hashWith(hash, { node: "P2.4", key: null })).key, null);
});

test("older links keep their clip and time and malformed run IDs stay in definition mode", () => {
  const old = parseHash("#/run/2026-12-01_smoke?node=P2.5&clip=clip_a&t=3.40");
  assert.equal(old.key, null);
  assert.equal(old.clip, "clip_a");
  assert.equal(old.t, "3.40");
  assert.equal(parseHash("#/run/%ZZ?tab=bad").runId, null);
  assert.equal(parseHash("#/run/%ZZ?tab=bad").tab, null);
});
