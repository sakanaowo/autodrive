// @ts-expect-error Node's test types are not part of the browser project.
import assert from "node:assert/strict";
// @ts-expect-error Node's test types are not part of the browser project.
import test from "node:test";
import edges from "./edges.fixture.json" with { type: "json" };
// @ts-expect-error Node 26 imports the TypeScript file directly.
import * as layout from "./layout.ts";

const {
  CARD_HEIGHT, CARD_WIDTH, LANES, LANE_LABEL_WIDTH, LANE_WIDTH,
  PLACEHOLDER_HEIGHT, PLACEHOLDER_POSITIONS, PLACEHOLDER_WIDTH, POSITIONS,
  TRAINING_SINKS, column, directNeighbors, drawnEdges, edgeRoute, focusViewport, intersectedCards, roundedPath, rowY,
} = layout;

function edgesFrom(pairs: string) {
  return pairs.split(" ").map((pair) => {
    const [source, target] = pair.split("→");
    return { source, target };
  });
}

test("transitive reduction keeps exactly the 16 visible pipeline dependencies", () => {
  const expected = edgesFrom(
    "raw→T1 raw→T3 T1→T2 T1→T4 T3→T3e T4→P1.1 T4→P2.5 T2→P2.1 T3→P2.1 " +
    "P1.1→P1.2 P1.1→E1 P2.1→P2.2 P2.2→P2.3 P2.2→P2.4 P2.4→P2.5 P2.5→E2",
  );
  assert.deepEqual(new Set(drawnEdges(edges)), new Set(expected));
  assert.equal(drawnEdges(edges).length, 16);
  assert.equal(edges.length, 23);
  assert.deepEqual(drawnEdges(edgesFrom("a→b a→c b→d c→d a→d")), edgesFrom("a→b a→c b→d c→d"));
  assert.deepEqual(drawnEdges(edgesFrom("a→b a→b b→c a→c a→c")), edgesFrom("a→b b→c"));
});

test("direct neighbors include dependencies removed from the drawing", () => {
  const neighbors = directNeighbors(edges, "P2.1");
  assert.deepEqual(neighbors.inputs, new Set(["T1", "T2", "T3"]));
  assert.deepEqual(neighbors.consumers, new Set(["P2.2"]));
  assert.equal(drawnEdges(edges).some(({ source, target }) => source === "T1" && target === "P2.2"), false);
  assert.equal(directNeighbors(edges, "T1").consumers.has("P2.2"), true);
});

const cards = [
  ...Object.entries(POSITIONS).map(([id, point]) => ({ id, ...point, width: CARD_WIDTH, height: CARD_HEIGHT })),
  ...Object.entries(PLACEHOLDER_POSITIONS).map(([id, point]) => ({
    id, ...point, width: PLACEHOLDER_WIDTH, height: PLACEHOLDER_HEIGHT,
  })),
];

test("cards occupy the specified columns and rows without overlapping", () => {
  assert.equal(LANE_LABEL_WIDTH, 150);
  assert.deepEqual([CARD_WIDTH, CARD_HEIGHT], [156, 100]);
  assert.deepEqual([PLACEHOLDER_WIDTH, PLACEHOLDER_HEIGHT], [120, 26]);
  assert.equal(column(1) - column(0) - CARD_WIDTH, 52);
  assert.deepEqual(POSITIONS, {
    T4: { x: column(2), y: rowY("preprocess", 0) },
    raw: { x: column(0), y: rowY("preprocess", 1) },
    T1: { x: column(1), y: rowY("preprocess", 1) },
    T2: { x: column(2), y: rowY("preprocess", 1) },
    T3: { x: column(1), y: rowY("preprocess", 2) },
    T3e: { x: column(1), y: rowY("preprocess", 3) },
    "P1.1": { x: column(3), y: rowY("phase1", 0) },
    "P1.2": { x: column(3), y: rowY("phase1", 1) },
    E1: { x: column(7), y: rowY("phase1", 0) },
    "P2.1": { x: column(3), y: rowY("phase2", 0) },
    "P2.2": { x: column(4), y: rowY("phase2", 0) },
    "P2.3": { x: column(4), y: rowY("phase2", 1) },
    "P2.4": { x: column(5), y: rowY("phase2", 0) },
    "P2.5": { x: column(6), y: rowY("phase2", 0) },
    E2: { x: column(7), y: rowY("phase2", 0) },
  });
  assert.equal(PLACEHOLDER_POSITIONS.phase0_placeholder.x, column(0));
  assert.equal(PLACEHOLDER_POSITIONS.phase0_placeholder.y + PLACEHOLDER_HEIGHT / 2, LANES.phase0.height / 2);
  for (const [lane, { id }] of Object.entries(TRAINING_SINKS)) {
    const { x, y } = PLACEHOLDER_POSITIONS[id];
    assert.equal(x, column(8));
    assert.equal(y + PLACEHOLDER_HEIGHT / 2, rowY(lane as "phase1" | "phase2", 0) + CARD_HEIGHT / 2);
  }
  for (const [index, a] of cards.entries()) {
    assert.ok(a.x >= 0 && a.x + a.width <= LANE_WIDTH, a.id);
    assert.ok(Object.values(LANES).some(({ y, height }) => a.y >= y && a.y + a.height <= y + height), a.id);
    for (const b of cards.slice(index + 1)) {
      assert.ok(
        a.x + a.width <= b.x || b.x + b.width <= a.x || a.y + a.height <= b.y || b.y + b.height <= a.y,
        `${a.id} overlaps ${b.id}`,
      );
    }
  }
});

function segments(points: layout.Point[]) {
  return points.slice(1).map((end, index) => {
    const start = points[index];
    assert.ok(start.x === end.x || start.y === end.y, "the segment must be orthogonal");
    assert.notDeepEqual(start, end);
    return {
      horizontal: start.y === end.y,
      left: Math.min(start.x, end.x), right: Math.max(start.x, end.x),
      top: Math.min(start.y, end.y), bottom: Math.max(start.y, end.y),
    };
  });
}

test("routes have no card intersections and exactly one wire crossing", () => {
  const routes = [
    ...drawnEdges(edges),
    ...Object.values(TRAINING_SINKS).map(({ id, source }) => ({ source, target: id })),
  ].map(({ source, target }) => {
    const route = edgeRoute(source, target);
    assert.equal(route.warning, false);
    assert.deepEqual(intersectedCards(source, target, route.points), []);
    return { id: `${source}→${target}`, segments: segments(route.points) };
  });

  const crossings = new Set<string>();
  for (const [index, route] of routes.entries()) {
    for (const a of route.segments) {
      for (const other of routes.slice(index + 1)) {
        for (const b of other.segments) {
          if (a.right < b.left || b.right < a.left || a.bottom < b.top || b.bottom < a.top) continue;

          // Count the fork at the end of the shorter branch as part of the shared horizontal run.
          const shared = [route, other].find(({ id }) => id === "T4→P1.1");
          const longer = [route, other].find(({ id }) => id === "T4→P2.5");
          const shortSegment = shared === route ? a : b;
          const longSegment = longer === route ? a : b;
          if (shared && longer && longSegment === longer.segments[0] && longSegment.horizontal) {
            const trunk = shared.segments[0];
            const overlaps = shortSegment === trunk && trunk.horizontal &&
              trunk.left === longSegment.left && trunk.top === longSegment.top && trunk.right < longSegment.right;
            const branches = shortSegment === shared.segments[1] && !shortSegment.horizontal &&
              shortSegment.left === trunk.right && shortSegment.top === longSegment.top;
            if (overlaps || branches) continue;
          }
          assert.notEqual(a.horizontal, b.horizontal, `${route.id} and ${other.id} share a segment`);
          const horizontal = a.horizontal ? a : b;
          const vertical = a.horizontal ? b : a;
          assert.ok(horizontal.left < vertical.left && vertical.left < horizontal.right);
          assert.ok(vertical.top < horizontal.top && horizontal.top < vertical.bottom);
          crossings.add([route.id, other.id].sort().join(" / ") + ` at ${vertical.left},${horizontal.top}`);
        }
      }
    }
  }
  assert.deepEqual([...crossings], [
    `P1.1→E1 / T4→P2.5 at ${column(6) + CARD_WIDTH / 2},${rowY("phase1", 0) + CARD_HEIGHT / 2}`,
  ]);
});

test("unexpected edges use one warning and a straight fallback, including when it crosses a card", () => {
  const messages: unknown[] = [];
  const original = console.error;
  console.error = (message) => { messages.push(message); };
  try {
    const route = edgeRoute("raw", "T2");
    assert.equal(route.warning, true);
    assert.equal(route.points.length, 2);
    assert.deepEqual(intersectedCards("raw", "T2", route.points), ["T1"]);
    edgeRoute("raw", "T2");
    assert.equal(messages.length, 1);
    assert.match(String(messages[0]), /raw.*T2.*T1/);
    assert.deepEqual(edgeRoute("raw", "missing").points, []);
    assert.equal(messages.length, 2);
    assert.match(String(messages[1]), /raw.*missing/);
  } finally {
    console.error = original;
  }
});

test("orthogonal corners round by 6 px and leave short segments and endpoints intact", () => {
  assert.equal(roundedPath([{ x: 0, y: 0 }, { x: 20, y: 0 }, { x: 20, y: 20 }]),
    "M 0 0 L 14 0 Q 20 0 20 6 L 20 20");
  assert.equal(roundedPath([{ x: 30, y: 4 }, { x: 20, y: 4 }, { x: 20, y: 0 }]),
    "M 30 4 L 22 4 Q 20 4 20 2 L 20 0");
  assert.equal(roundedPath([{ x: 0, y: 0 }, { x: 10, y: 9 }]), "M 0 0 L 10 9");
});

test("routes use matched rows, check ports, and ordered wire lanes into P2.1", () => {
  for (const { source, target } of edgesFrom("raw→T1 T1→T2 P1.1→E1 P2.1→P2.2 P2.2→P2.4 P2.4→P2.5 P2.5→E2")) {
    const route = edgeRoute(source, target);
    assert.deepEqual([route.sourceHandle, route.targetHandle], ["right", "left"]);
    assert.equal(route.points.length, 2);
    assert.equal(route.points[0].y, route.points[1].y);
  }
  for (const { source, target } of edgesFrom("T3→T3e P1.1→P1.2 P2.2→P2.3")) {
    const route = edgeRoute(source, target);
    assert.deepEqual([route.sourceHandle, route.targetHandle], ["bottom", "top"]);
    assert.equal(route.points.length, 2);
    assert.equal(route.points[0].x, route.points[1].x);
  }
  const fromT2 = edgeRoute("T2", "P2.1").points;
  const fromT3 = edgeRoute("T3", "P2.1").points;
  assert.ok(column(2) + CARD_WIDTH < fromT3[1].x && fromT3[1].x < fromT2[1].x && fromT2[1].x < column(3));
  assert.ok(fromT2[3].y < fromT3[3].y);
  for (const { id, source } of Object.values(TRAINING_SINKS)) {
    const { points } = edgeRoute(source, id);
    assert.equal(points.length, 2);
    assert.equal(points[0].y, points[1].y);
    assert.equal(points[1].x, PLACEHOLDER_POSITIONS[id].x);
  }
});

function visible(id: string, view: { x: number; y: number; zoom: number }, width: number, height: number) {
  const { x, y } = POSITIONS[id];
  return x * view.zoom + view.x >= 0 && (x + CARD_WIDTH) * view.zoom + view.x <= width
    && y * view.zoom + view.y >= 0 && (y + CARD_HEIGHT) * view.zoom + view.y <= height;
}

test("focus fits direct neighbors where possible and keeps the selected card visible at minimum zoom", () => {
  const keyframeNeighbors = ["T1", "T2", "T3", "P2.2"];
  const wide = focusViewport("P2.1", keyframeNeighbors, 760, 850)!;
  assert.ok(wide.zoom > 0.65 && wide.zoom <= 1);
  for (const id of ["P2.1", ...keyframeNeighbors]) assert.ok(visible(id, wide, 760, 850), id);

  const tight = focusViewport("P2.1", keyframeNeighbors, 515, 625)!;
  assert.equal(tight.zoom, 0.65);
  for (const id of ["P2.1", ...keyframeNeighbors]) assert.ok(visible(id, tight, 515, 625), id);

  const input = directNeighbors(edges, "T1");
  const narrow = focusViewport("T1", [...input.inputs, ...input.consumers], 550, 635)!;
  assert.equal(narrow.zoom, 0.65);
  for (const id of ["T1", "raw", "T2", "T4"]) assert.ok(visible(id, narrow, 550, 635), id);

  const large = focusViewport("E1", ["P1.1"], 2000, 1500)!;
  assert.equal(large.zoom, 1);
  assert.ok(visible("E1", large, 2000, 1500));
  assert.ok(visible("P1.1", large, 2000, 1500));
});

test("focus falls back to the full graph for an unknown selection and ignores unplaced neighbors", () => {
  assert.equal(focusViewport("missing", ["T1"], 550, 635), undefined);
  assert.deepEqual(focusViewport("T1", ["missing"], 550, 635), focusViewport("T1", [], 550, 635));
});
