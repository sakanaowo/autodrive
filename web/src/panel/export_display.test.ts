// @ts-expect-error Node's test types are not part of the browser project.
import assert from "node:assert/strict";
// @ts-expect-error Node's test types are not part of the browser project.
import test from "node:test";
// @ts-expect-error Node 26 imports the TypeScript file directly.
import { exportTimestamp, nodeStatusKey, panelTabs, panelTab } from "./export_display.ts";

test("export panels offer overview and technical, including from old data links", () => {
  assert.deepEqual(panelTabs(1), ["overview", "technical"]);
  assert.deepEqual(panelTabs(2), ["overview", "technical"]);
  assert.deepEqual(panelTabs(undefined), ["overview", "data", "technical"]);
  assert.equal(panelTab(1, "data"), "overview");
  assert.equal(panelTab(2, "technical"), "technical");
  assert.equal(panelTab(undefined, "data"), "data");
});

test("only the two completed and pending export statuses have their own labels", () => {
  assert.equal(nodeStatusKey("run", true), "status.exported");
  assert.equal(nodeStatusKey("not_run", true), "status.not_exported");
  assert.equal(nodeStatusKey("failed", true), "status.failed");
  assert.equal(nodeStatusKey("run", false), "status.run");
});

test("export dates show the server's local day and time for old and new packs", () => {
  assert.equal(exportTimestamp("2026-12-02T07:08:09"), "02/12 07:08");
  assert.equal(exportTimestamp("2026-12-02T23:58:59.120+07:00"), "02/12 23:58");
  assert.equal(exportTimestamp("invalid"), "—");
});
