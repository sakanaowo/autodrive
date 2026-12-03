// @ts-expect-error Node's test types are not part of the browser project.
import assert from "node:assert/strict";
// @ts-expect-error Node's test types are not part of the browser project.
import test from "node:test";
// @ts-expect-error Node 26 imports the TypeScript file directly.
import { exportFolder, shortFolderName, exportTimestamp, formatStorageSize, missingSourceImageCount, nodeStatusKey, panelTabs, panelTab } from "./export_display.ts";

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

test("storage sizes use one decimal below 1000 MB and two decimals from 1 GB", () => {
  assert.deepEqual(formatStorageSize(0, "en"), { unit: "mb", value: "0.0" });
  assert.deepEqual(formatStorageSize(999.94, "en"), { unit: "mb", value: "999.9" });
  assert.deepEqual(formatStorageSize(999.95, "en"), { unit: "gb", value: "1.00" });
  assert.deepEqual(formatStorageSize(999.96, "vi"), { unit: "gb", value: "1,00" });
  assert.deepEqual(formatStorageSize(1000, "en"), { unit: "gb", value: "1.00" });
  assert.deepEqual(formatStorageSize(1645.23, "vi"), { unit: "gb", value: "1,65" });
  assert.deepEqual(formatStorageSize(12.34, "vi"), { unit: "mb", value: "12,3" });
});

test("only a structured missing image response provides a count for the dialog", () => {
  const detail = { code: "missing_source_images", count: 2 };
  assert.equal(missingSourceImageCount({ status: 422, detail }), 2);
  assert.equal(missingSourceImageCount({ status: 500, detail }), undefined);
  assert.equal(missingSourceImageCount({ status: 422, detail: { ...detail, count: 0 } }), undefined);
  assert.equal(missingSourceImageCount(new Error("Network error")), undefined);
});

test("folder labels use only the last path segment", () => {
  assert.equal(shortFolderName("/tmp/export packs///"), "export packs");
  assert.equal(shortFolderName("/"), "/");
  assert.equal(exportFolder("/tmp/mentor/demo_pack"), "/tmp/mentor");
  assert.equal(shortFolderName("E:\\export packs\\"), "export packs");
  assert.equal(shortFolderName("E:\\"), "E:\\");
  assert.equal(shortFolderName("\\\\server\\share\\packs"), "packs");
  assert.equal(exportFolder("E:\\demo_pack"), "E:\\");
  assert.equal(exportFolder("\\\\server\\share\\packs\\demo_pack"), "\\\\server\\share\\packs");
  assert.equal(shortFolderName("/tmp/clip\\name"), "clip\\name");
});
