// @ts-expect-error Node's test types are not part of the browser project.
import assert from "node:assert/strict";
// @ts-expect-error Node's test types are not part of the browser project.
import test from "node:test";
// @ts-expect-error Node 26 imports the TypeScript file directly.
import { createImageQueue } from "./image_queue.ts";

function deferred() {
  let resolve!: () => void;
  let reject!: (reason: Error) => void;
  const promise = new Promise<void>((done, fail) => { resolve = done; reject = fail; });
  return { promise, resolve, reject };
}

test("starts images in order with six slots and advances after successes and failures", async () => {
  const enqueue = createImageQueue();
  const started: number[] = [];
  const images = Array.from({ length: 9 }, deferred);
  for (const [index, { promise }] of images.entries()) {
    enqueue(() => {
      started.push(index);
      return promise;
    });
  }
  assert.deepEqual(started, [0, 1, 2, 3, 4, 5]);
  images[3].resolve();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(started, [0, 1, 2, 3, 4, 5, 6]);
  images[4].reject(new Error("Image unavailable"));
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(started, [0, 1, 2, 3, 4, 5, 6, 7]);
});

test("removes stale queued images and frees active slots even when the loader ignores abort", async () => {
  const enqueue = createImageQueue(1);
  const started: string[] = [];
  const active = deferred();
  const cancelActive = enqueue(() => { started.push("active"); return active.promise; });
  const cancelQueued = enqueue(async () => { started.push("stale"); });
  enqueue(async () => { started.push("current"); });
  cancelActive();
  cancelQueued();
  assert.deepEqual(started, ["active"]);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(started, ["active", "current"]);
  active.resolve();
});

test("a timed-out request releases its slot and its successor gets a fresh timeout", async () => {
  const enqueue = createImageQueue(1, 20);
  const events: string[] = [];
  enqueue((signal) => new Promise((_resolve, reject) => {
    events.push("slow");
    signal.addEventListener("abort", () => {
      events.push(signal.reason.name);
      reject(signal.reason);
    }, { once: true });
  }));
  enqueue(async (signal) => {
    signal.throwIfAborted();
    events.push("next");
  });
  assert.deepEqual(events, ["slow"]);
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.deepEqual(events, ["slow", "TimeoutError", "next"]);
});

test("cancelling an active request aborts its signal promptly", async () => {
  const enqueue = createImageQueue(1);
  const events: string[] = [];
  const cancel = enqueue((signal) => new Promise((_resolve, reject) => {
    signal.addEventListener("abort", () => {
      events.push(signal.reason.name);
      reject(signal.reason);
    }, { once: true });
  }));
  enqueue(async () => { events.push("next"); });
  cancel();
  assert.deepEqual(events, ["AbortError"]);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(events, ["AbortError", "next"]);
});
