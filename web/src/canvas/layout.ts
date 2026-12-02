import type { PipelineGraph, PipelineLaneId } from "../api";

export interface Point {
  x: number;
  y: number;
}

type Dependency = PipelineGraph["edges"][number];
type Cell = readonly [lane: PipelineLaneId, column: number, row: number];

export const CARD_WIDTH = 156;
export const CARD_HEIGHT = 100;
export const PLACEHOLDER_WIDTH = 120;
export const PLACEHOLDER_HEIGHT = 26;
export const LANE_LABEL_WIDTH = 150;
export const FIT_PADDING = 0.04;
export const FOCUS_MIN_ZOOM = 0.65;
export const FIT_MAX_ZOOM = 1;
const COLUMN_GAP = 52;
const ROW_GAP = 12;
const PHASE0_ROW_HEIGHT = 48;
const LANE_INSET = 8;
const LANE_GAP = 8;

const STEP_CELLS: Record<string, Cell> = {
  T4: ["preprocess", 2, 0],
  raw: ["preprocess", 0, 1],
  T1: ["preprocess", 1, 1],
  T2: ["preprocess", 2, 1],
  T3: ["preprocess", 1, 2],
  T3e: ["preprocess", 1, 3],
  "P1.1": ["phase1", 3, 0],
  "P1.2": ["phase1", 3, 1],
  E1: ["phase1", 7, 0],
  "P2.1": ["phase2", 3, 0],
  "P2.2": ["phase2", 4, 0],
  "P2.3": ["phase2", 4, 1],
  "P2.4": ["phase2", 5, 0],
  "P2.5": ["phase2", 6, 0],
  E2: ["phase2", 7, 0],
};

export const CHECK_STEPS = new Set(["T3e", "P1.2", "P2.3"]);

export const TRAINING_SINKS = {
  phase1: { source: "E1", id: "phase1_sink" },
  phase2: { source: "E2", id: "phase2_sink" },
} as const;

const PLACEHOLDER_CELLS = {
  phase0_placeholder: ["phase0", 0, 0],
  [TRAINING_SINKS.phase1.id]: ["phase1", 8, 0],
  [TRAINING_SINKS.phase2.id]: ["phase2", 8, 0],
} satisfies Record<string, Cell>;

const cells = [...Object.values(STEP_CELLS), ...Object.values(PLACEHOLDER_CELLS)];
const laneOrder: PipelineLaneId[] = ["phase0", "preprocess", "phase1", "phase2"];

function rowHeight(lane: PipelineLaneId) {
  return lane === "phase0" ? PHASE0_ROW_HEIGHT : CARD_HEIGHT;
}

let laneY = 0;
export const LANES = Object.fromEntries(laneOrder.map((lane) => {
  const lastRow = Math.max(...cells.filter(([id]) => id === lane).map(([, , row]) => row));
  const height = (lastRow + 1) * rowHeight(lane) + lastRow * ROW_GAP + 2 * LANE_INSET;
  const y = laneY;
  laneY += height + LANE_GAP;
  return [lane, { y, height }];
})) as Record<PipelineLaneId, { y: number; height: number }>;

export function column(index: number) {
  return LANE_LABEL_WIDTH + LANE_INSET + index * (CARD_WIDTH + COLUMN_GAP);
}

export function rowY(lane: PipelineLaneId, index: number) {
  return LANES[lane].y + LANE_INSET + index * (rowHeight(lane) + ROW_GAP);
}

export const GRAPH_HEIGHT = laneY - LANE_GAP;

export const POSITIONS: Record<string, Point> = Object.fromEntries(
  Object.entries(STEP_CELLS).map(([id, [lane, col, row]]) => [id, { x: column(col), y: rowY(lane, row) }]),
);
export const PLACEHOLDER_POSITIONS: Record<string, Point> = Object.fromEntries(
  Object.entries(PLACEHOLDER_CELLS).map(([id, [lane, col, row]]) => [
    id,
    { x: column(col), y: rowY(lane, row) + (rowHeight(lane) - PLACEHOLDER_HEIGHT) / 2 },
  ]),
);
export const LANE_WIDTH = Math.max(
  ...Object.values(POSITIONS).map(({ x }) => x + CARD_WIDTH),
  ...Object.values(PLACEHOLDER_POSITIONS).map(({ x }) => x + PLACEHOLDER_WIDTH),
) + LANE_INSET;

export function drawnEdges(edges: readonly Dependency[]) {
  const outgoing = new Map<string, string[]>();
  for (const { source, target } of edges) {
    const targets = outgoing.get(source) ?? [];
    targets.push(target);
    outgoing.set(source, targets);
  }

  return edges.filter(({ source, target }) => {
    const pending = (outgoing.get(source) ?? []).filter((neighbor) => neighbor !== target);
    const visited = new Set([source]);
    while (pending.length > 0) {
      const current = pending.pop()!;
      if (current === target) return false;
      if (visited.has(current)) continue;
      visited.add(current);
      pending.push(...(outgoing.get(current) ?? []));
    }
    return true;
  });
}

export function directNeighbors(edges: readonly Dependency[], id: string | null) {
  const inputs = new Set<string>();
  const consumers = new Set<string>();
  for (const { source, target } of edges) {
    if (target === id) inputs.add(source);
    if (source === id) consumers.add(target);
  }
  return { inputs, consumers };
}

export const PORTS = {
  right: { type: "source", side: "right", x: 1, y: 0.5 },
  right_upper: { type: "source", side: "right", x: 1, y: 0.4 },
  right_lower: { type: "source", side: "right", x: 1, y: 0.6 },
  bottom: { type: "source", side: "bottom", x: 0.5, y: 1 },
  top: { type: "target", side: "top", x: 0.5, y: 0 },
  left: { type: "target", side: "left", x: 0, y: 0.5 },
  left_upper: { type: "target", side: "left", x: 0, y: 0.4 },
  left_lower: { type: "target", side: "left", x: 0, y: 0.6 },
} as const;

type Port = keyof typeof PORTS;

function portPoint(id: string, port: Port): Point {
  const card = POSITIONS[id];
  const position = card ?? PLACEHOLDER_POSITIONS[id];
  const width = card ? CARD_WIDTH : PLACEHOLDER_WIDTH;
  const height = card ? CARD_HEIGHT : PLACEHOLDER_HEIGHT;
  return { x: position.x + width * PORTS[port].x, y: position.y + height * PORTS[port].y };
}

export function edgeRoute(source: string, target: string) {
  const from = POSITIONS[source];
  const to = POSITIONS[target] ?? PLACEHOLDER_POSITIONS[target];
  const vertical = from.x === to.x;
  let sourceHandle: Port = vertical ? "bottom" : "right";
  let targetHandle: Port = vertical || source === "T4" ? "top" : "left";

  // Offset these branches from the straight dependencies on the same card.
  if (source === "T1" && target === "T4") sourceHandle = "right_upper";
  if (source === "raw" && target === "T3") sourceHandle = "right_lower";
  if (source === "T2" && target === "P2.1") targetHandle = "left_upper";
  if (source === "T3" && target === "P2.1") targetHandle = "left_lower";

  const start = portPoint(source, sourceHandle);
  const end = portPoint(target, targetHandle);
  const points = [start];

  if (start.x !== end.x && start.y !== end.y) {
    if (targetHandle === "top") {
      points.push({ x: end.x, y: start.y });
    } else {
      const gapFraction = targetHandle === "left_upper" ? 2 / 3 : targetHandle === "left_lower" ? 1 / 3 : 1 / 2;
      const bendX = to.x - COLUMN_GAP * (1 - gapFraction);
      points.push({ x: bendX, y: start.y }, { x: bendX, y: end.y });
    }
  }

  points.push(end);
  return { sourceHandle, targetHandle, points };
}

function focusCenter(start: number, end: number, selected: number, span: number) {
  if (end - start <= span) return (start + end) / 2;
  // Keep the selection in view when the bounds overflow at minimum zoom.
  const paddedHalfSpan = span / (1 + FIT_PADDING) / 2;
  return Math.min(end - paddedHalfSpan, Math.max(start + paddedHalfSpan, selected));
}

export function focusViewport(selected: string, neighbors: Iterable<string>, width: number, height: number) {
  const card = POSITIONS[selected];
  const group = [card, ...Array.from(neighbors, (id) => POSITIONS[id])];
  const left = Math.min(...group.map(({ x }) => x));
  const right = Math.max(...group.map(({ x }) => x)) + CARD_WIDTH;
  const top = Math.min(...group.map(({ y }) => y));
  const bottom = Math.max(...group.map(({ y }) => y)) + CARD_HEIGHT;
  const fitScale = 1 + FIT_PADDING;
  const fitZoom = Math.min(width / (right - left), height / (bottom - top)) / fitScale;
  const zoom = Math.max(FOCUS_MIN_ZOOM, Math.min(FIT_MAX_ZOOM, fitZoom));
  const centerX = focusCenter(left, right, card.x + CARD_WIDTH / 2, width / zoom);
  const centerY = focusCenter(top, bottom, card.y + CARD_HEIGHT / 2, height / zoom);
  return { x: width / 2 - centerX * zoom, y: height / 2 - centerY * zoom, zoom };
}
