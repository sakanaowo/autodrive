// @ts-expect-error Node's test types are not part of the browser project.
import assert from "node:assert/strict";
// @ts-expect-error Node's test types are not part of the browser project.
import test from "node:test";
// @ts-expect-error Node imports the TypeScript file directly.
import { inspectionSamples, parseConversation, parseTokens, tokenCounts } from "./conversation_data.ts";

test("groups only matching inspection artifacts, including legacy image-only output", () => {
  const dir = "phase1/02_conversation/";
  const paths = ["03-03_t0_2.2s_input.png", "03-03_t0_2.2s_conversation.txt", "03-03_t0_2.2s_tokens.txt",
    "28-02_t0_4.0s_input.png", "notes.txt"];
  assert.deepEqual(inspectionSamples(paths.map((path) => dir + path)), [
    { stem: dir + "03-03_t0_2.2s", clipLabel: "03/03", time: 2.2, input: dir + paths[0],
      conversation: dir + paths[1], tokens: dir + paths[2] },
    { stem: dir + "28-02_t0_4.0s", clipLabel: "28/02", time: 4, input: dir + paths[3] },
  ]);
});

test("shows only the reported P1.2 example and hides examples explicitly absent from the report", () => {
  const dir = "phase1/02_conversation/";
  const paths = [dir + "old_input.png", dir + "current_input.png", dir + "current_tokens.txt", dir + "current_summary.json",
    dir + "nested/current_input.png"];
  assert.deepEqual(inspectionSamples(paths, dir + "current_summary.json").map(({ stem }) => stem), [dir + "current"]);
  assert.deepEqual(inspectionSamples(paths, null), []);
});

test("reads the exact sample and dialogue without paths, frame markers or the processor dump", () => {
  const data = parseConversation([
    "# Sample conversation 20260303_0900_VF6_01/2200000",
    "[system]", "  text: Drive safely.", "On every road.", "", "[user]",
    "  text: Left camera: ", "  text: frame 0 ", "  image: raw/clip/CAMERA/CAM_P_L/1.jpg",
    "  text: Front camera: ", "  text: frame 0 ", "  image: raw/clip/CAMERA/CAM_P_F/2.jpg",
    "  text: <|traj_history_start|><|traj_history|> ×45<|traj_history_end|>",
    "  text: output the future trajectory.", "", "[assistant]",
    "  text: <|traj_future_start|><|traj_future|> ×128<|traj_future_end|>", "",
    "# Processor input", "[system]", "  text: Processor dump",
  ].join("\r\n"));
  assert.equal(data.sampleId, "20260303_0900_VF6_01/2200000");
  assert.deepEqual(data.images, { CAM_P_L: 1, CAM_P_F: 1 });
  assert.deepEqual(data.messages, [
    { role: "system", parts: [{ kind: "text", text: "Drive safely.\nOn every road." }] },
    { role: "user", parts: [{ kind: "image" }, { kind: "past" }, { kind: "text", text: "output the future trajectory." }] },
    { role: "assistant", parts: [{ kind: "future" }] },
  ]);
});

test("loss includes the two textual boundary tokens, outside the future trajectory count", () => {
  const { rows, rest } = parseTokens([
    "  0-4    5 text                      prompt",
    "  5-14   10 image                     image pad",
    " 15-59   45 past trajectory           bin",
    " 60-60   1 text                  c\u00f3   start",
    " 61-188  128 future trajectory    c\u00f3   bin",
    " 189-189 1 text                  c\u00f3   end",
    "# trajectory bins", "[0, 1]",
  ].join("\n"));
  assert.deepEqual(tokenCounts(rows), { total: 190, image: 10, text: 5, past: 45, future: 128, loss: 130 });
  assert.equal(rest, "[0, 1]");
  assert.equal(rows[3].content, "start");
});
