// @ts-expect-error Node's test types are not part of the browser project.
import assert from "node:assert/strict";
// @ts-expect-error Node's test types are not part of the browser project.
import test from "node:test";
// @ts-expect-error Node imports the TypeScript file directly.
import { cocValueKey, keyframeKey } from "./coc_data.ts";

test("structured CoC enum values map to bilingual keys", () => {
  assert.equal(cocValueKey("  Yield (agent right-of-way) "), "data.coc_value.yield_agent_right_of_way");
  assert.equal(cocValueKey("Lane keeping & centering"), "data.coc_value.lane_keeping_centering");
  assert.equal(cocValueKey("Yield/Stop control"), "data.coc_value.yield_stop_control");
});

test("keyframes at the same time from different clips have distinct identities", () => {
  assert.notEqual(
    keyframeKey({ clip_id: "20260228_0930_VF6_01", t_us: 2200000 }),
    keyframeKey({ clip_id: "20260303_0900_VF6_01", t_us: 2200000 }),
  );
});
