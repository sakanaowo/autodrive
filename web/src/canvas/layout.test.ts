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

test("retain all non-T1 dependencies and only the irreducible T1 edges", () => {
  const expected = edgesFrom(
    "raw→T1 raw→T3 T1→T2 T1→P1.1 T3→T3e T2→P2.1 T2→P2.2 T3→P2.1 " +
    "P1.1→P1.2 P1.2→E1 P2.1→P2.2 P2.2→P2.3 P2.2→P2.4 P2.2→P2.5 " +
    "P2.3→P2.4 P2.4→P2.5 P2.5→E2",
  );
  assert.deepEqual(new Set(drawnEdges(edges)), new Set(expected));
  assert.equal(drawnEdges(edges).length, 17);
  assert.deepEqual(drawnEdges(edgesFrom("T1→a T1→a a→b T1→b T1→b a→c a→c b→c")),
    edgesFrom("T1→a a→b a→c b→c"));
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
  assert.ok(1582 / (LANE_WIDTH * (1 + layout.FIT_PADDING)) >= 0.78);
  for (const [lane, ids] of [
    ["phase1", ["P1.1", "P1.2", "E1"]],
    ["phase2", ["P2.1", "P2.2", "P2.3", "P2.4", "P2.5", "E2"]],
  ] as const) {
    assert.deepEqual(ids.map((id) => POSITIONS[id].y), ids.map(() => rowY(lane, 0)));
    const xs = ids.map((id) => POSITIONS[id].x);
    assert.deepEqual(xs, [...xs].sort((a, b) => a - b));
  }
  assert.equal(POSITIONS.E1.x, POSITIONS.E2.x);
  assert.equal(POSITIONS.T3.x, POSITIONS.T3e.x);
  assert.ok(POSITIONS.T3.y < POSITIONS.T3e.y);
  assert.equal(PLACEHOLDER_POSITIONS.phase0_placeholder.x, column(0));
  assert.equal(PLACEHOLDER_POSITIONS.phase0_placeholder.y + PLACEHOLDER_HEIGHT / 2, LANES.phase0.height / 2);
  for (const [lane, { id }] of Object.entries(TRAINING_SINKS)) {
    const { x, y } = PLACEHOLDER_POSITIONS[id];
    assert.equal(x, column(9));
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

test("routes have no card intersections and exactly the permitted wire crossings", () => {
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
  assert.deepEqual([...crossings], []);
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

test("primary edges stay straight and bypass edges use the lane channels", () => {
  for (const { source, target } of edgesFrom("raw→T1 T1→T2 P1.1→P1.2 P1.2→E1 P2.1→P2.2 P2.2→P2.3 P2.3→P2.4 P2.4→P2.5 P2.5→E2")) {
    const route = edgeRoute(source, target);
    assert.deepEqual([route.sourceHandle, route.targetHandle], ["right", "left"]);
    assert.equal(route.points.length, 2);
    assert.equal(route.points[0].y, route.points[1].y);
  }
  assert.ok(edgeRoute("P2.2", "P2.4").points[1].y < POSITIONS["P2.3"].y);
  assert.ok(edgeRoute("P2.2", "P2.5").points[1].y > POSITIONS["P2.4"].y + CARD_HEIGHT);
  assert.deepEqual([edgeRoute("T3", "T3e").sourceHandle, edgeRoute("T3", "T3e").targetHandle], ["bottom", "top"]);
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

function projectedCenter(id: string, view: { x: number; y: number; zoom: number }) {
  const card = POSITIONS[id];
  return {
    x: (card.x + CARD_WIDTH / 2) * view.zoom + view.x,
    y: (card.y + CARD_HEIGHT / 2) * view.zoom + view.y,
  };
}

test("focus fits direct neighbors when they fit around the selected card's vertical center", () => {
  const neighbors = ["T1", "T2", "T3", "P2.2"];
  const view = focusViewport("P2.1", neighbors, 760, 1200)!;
  assert.ok(view.zoom > 0.85 && view.zoom <= 1);
  assert.equal(projectedCenter("P2.1", view).y, 600);
  for (const id of ["P2.1", ...neighbors]) assert.ok(visible(id, view, 760, 1200), id);
});

test("focus centers the selected card in both axes at the minimum zoom", () => {
  for (const [id, width, height] of [["P2.2", 570, 640], ["E1", 470, 500], ["P2.1", 760, 620]] as const) {
    const { inputs, consumers } = directNeighbors(edges, id);
    const view = focusViewport(id, [...inputs, ...consumers], width, height)!;
    assert.equal(view.zoom, 0.85);
    const center = projectedCenter(id, view);
    assert.ok(Math.abs(center.x - width / 2) < 1e-6);
    assert.ok(Math.abs(center.y - height / 2) < 1e-6);
    assert.ok(visible(id, view, width, height));
  }
});

test("focus falls back to the full graph for an unknown selection and ignores unplaced neighbors", () => {
  assert.equal(focusViewport("missing", ["T1"], 550, 635), undefined);
  assert.deepEqual(focusViewport("T1", ["missing"], 550, 635), focusViewport("T1", [], 550, 635));
});
