// @ts-expect-error Node's test types are not part of the browser project.
import assert from "node:assert/strict";
// @ts-expect-error Node's test types are not part of the browser project.
import test from "node:test";
// @ts-expect-error Node 26 imports the TypeScript file directly.
import { clipAddError, folderPickError } from "./folder_choice.ts";

test("only unavailable native dialogs fall back to the in-app picker", () => {
  assert.equal(folderPickError({ status: 501 }), "fallback");
  assert.equal(folderPickError({ status: 409 }), "folder.native_busy");
  assert.equal(folderPickError({ status: 403 }), "folder.choose_failed");
  assert.equal(folderPickError(new Error("offline")), "folder.choose_failed");
});

test("missing input messages use camera IDs and translated labels, without server paths", () => {
  const error = {
    status: 422,
    missing: ["CAMERA/CAM_P_* (có 7/8 camera)", "OTHERS/*NAV*.csv", "Calibration_params: /private/path"],
    detail: { missing_cameras: ["CAM_P_R"] },
  };
  const t = (key: string, vars?: Record<string, string | number>) => vars ? `${key} ${vars.items}` : key;
  assert.equal(clipAddError(error, t), "run.clip_missing CAM_P_R, NAV, folder.calibration");
  assert.equal(clipAddError({ status: 422, missing: [error.missing[0]] }, t),
    "run.clip_missing folder.cameras");
  assert.equal(clipAddError({ status: 409, detail: { code: "clip_already_added" } }, t), "folder.clip_already_added");
  assert.equal(clipAddError({ status: 403 }, t), "folder.choose_failed");
});
