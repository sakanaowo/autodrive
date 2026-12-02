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
export const FOCUS_MIN_ZOOM = 0.85;
export const FIT_MAX_ZOOM = 1;
const COLUMN_GAP = 26;
const ROW_GAP = 12;
const PHASE0_ROW_HEIGHT = 48;
const LANE_INSET = 8;
const VERTICAL_INSET = 16;
const CHANNEL_OFFSET = 10;
const LANE_GAP = 8;
const UPPER_PORT_FRACTION = 0.4;
const LOWER_PORT_FRACTION = 0.6;
const LEFT_CHANNEL_FRACTION = 1 / 3;
const RIGHT_CHANNEL_FRACTION = 2 / 3;
const MIDDLE_CHANNEL_FRACTION = 1 / 2;
const CORNER_RADIUS = 6;

const STEP_CELLS: Record<string, Cell> = {
  raw: ["preprocess", 0, 0],
  T1: ["preprocess", 1, 0],
  T2: ["preprocess", 2, 0],
  T3: ["preprocess", 1, 1],
  T3e: ["preprocess", 1, 2],
  "P1.1": ["phase1", 3, 0],
  "P1.2": ["phase1", 5, 0],
  E1: ["phase1", 8, 0],
  "P2.1": ["phase2", 3, 0],
  "P2.2": ["phase2", 4, 0],
  "P2.3": ["phase2", 5, 0],
  "P2.4": ["phase2", 6, 0],
  "P2.5": ["phase2", 7, 0],
  E2: ["phase2", 8, 0],
};

export const CHECK_STEPS = new Set(["T3e", "P1.2", "P2.3"]);

export const TRAINING_SINKS = {
  phase1: { source: "E1", id: "phase1_sink" },
  phase2: { source: "E2", id: "phase2_sink" },
} as const;

const PLACEHOLDER_CELLS = {
  phase0_placeholder: ["phase0", 0, 0],
  [TRAINING_SINKS.phase1.id]: ["phase1", 9, 0],
  [TRAINING_SINKS.phase2.id]: ["phase2", 9, 0],
} satisfies Record<string, Cell>;

const cells = [...Object.values(STEP_CELLS), ...Object.values(PLACEHOLDER_CELLS)];
const laneOrder: PipelineLaneId[] = ["phase0", "preprocess", "phase1", "phase2"];

function rowHeight(lane: PipelineLaneId) {
  return lane === "phase0" ? PHASE0_ROW_HEIGHT : CARD_HEIGHT;
}

let laneY = 0;
export const LANES = Object.fromEntries(laneOrder.map((lane) => {
  const lastRow = Math.max(...cells.filter(([id]) => id === lane).map(([, , row]) => row));
  const height = (lastRow + 1) * rowHeight(lane) + lastRow * ROW_GAP + 2 * VERTICAL_INSET;
  const y = laneY;
  laneY += height + LANE_GAP;
  return [lane, { y, height }];
})) as Record<PipelineLaneId, { y: number; height: number }>;

export function column(index: number) {
  return LANE_LABEL_WIDTH + LANE_INSET + index * (CARD_WIDTH + COLUMN_GAP);
}

export function rowY(lane: PipelineLaneId, index: number) {
  return LANES[lane].y + VERTICAL_INSET + index * (rowHeight(lane) + ROW_GAP);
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
  const outgoing = new Map<string, Set<string>>();
  const unique = edges.filter(({ source, target }) => {
    const targets = outgoing.get(source) ?? new Set<string>();
    if (targets.has(target)) return false;
    targets.add(target);
    outgoing.set(source, targets);
    return true;
  });

  return unique.filter(({ source, target }) => {
    if (source !== "T1") return true;
    const pending = [...(outgoing.get(source) ?? [])].filter((neighbor) => neighbor !== target);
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
  right_upper: { type: "source", side: "right", x: 1, y: UPPER_PORT_FRACTION },
  right_lower: { type: "source", side: "right", x: 1, y: LOWER_PORT_FRACTION },
  bottom: { type: "source", side: "bottom", x: 0.5, y: 1 },
  top_out: { type: "source", side: "top", x: 0.68, y: 0 },
  bottom_in: { type: "target", side: "bottom", x: 0.5, y: 1 },
  top: { type: "target", side: "top", x: 0.5, y: 0 },
  left: { type: "target", side: "left", x: 0, y: 0.5 },
  left_upper: { type: "target", side: "left", x: 0, y: UPPER_PORT_FRACTION },
  left_lower: { type: "target", side: "left", x: 0, y: LOWER_PORT_FRACTION },
} as const;

type Port = keyof typeof PORTS;
type Card = Point & { width: number; height: number };

const cards = new Map<string, Card>([
  ...Object.entries(POSITIONS).map(([id, point]): [string, Card] => [
    id, { ...point, width: CARD_WIDTH, height: CARD_HEIGHT },
  ]),
  ...Object.entries(PLACEHOLDER_POSITIONS).map(([id, point]): [string, Card] => [
    id, { ...point, width: PLACEHOLDER_WIDTH, height: PLACEHOLDER_HEIGHT },
  ]),
]);

function portPoint(card: Card, port: Port): Point {
  return { x: card.x + card.width * PORTS[port].x, y: card.y + card.height * PORTS[port].y };
}

type Ports = readonly [source: Port, target: Port, channel?: "above" | "below" | "feed"];
const HORIZONTAL: Ports = ["right", "left"];
const ROUTE_PORTS = new Map<string, Ports>([
  ["raw→T1", HORIZONTAL],
  ["raw→T3", ["right_lower", "left"]],
  ["T1→T2", HORIZONTAL],
  ["T1→P1.1", ["top_out", "top", "above"]],
  ["T3→T3e", ["bottom", "top"]],
  ["T2→P2.1", ["right", "left_upper"]],
  ["T2→P2.2", ["right_upper", "top", "feed"]],
  ["T3→P2.1", ["right", "left_lower"]],
  ["P1.1→P1.2", HORIZONTAL],
  ["P1.2→E1", HORIZONTAL],
  ["P2.1→P2.2", HORIZONTAL],
  ["P2.2→P2.3", HORIZONTAL],
  ["P2.2→P2.4", ["top_out", "top", "above"]],
  ["P2.2→P2.5", ["bottom", "bottom_in", "below"]],
  ["P2.3→P2.4", HORIZONTAL],
  ["P2.4→P2.5", HORIZONTAL],
  ["P2.5→E2", HORIZONTAL],
  [`E1→${TRAINING_SINKS.phase1.id}`, HORIZONTAL],
  [`E2→${TRAINING_SINKS.phase2.id}`, HORIZONTAL],
]);

function segmentIntersectsCard(start: Point, end: Point, card: Card) {
  const left = Math.max(card.x, Math.min(start.x, end.x));
  const right = Math.min(card.x + card.width, Math.max(start.x, end.x));
  if (right < left) return false;
  let y1 = start.y;
  let y2 = end.y;
  if (start.x !== end.x) {
    const slope = (end.y - start.y) / (end.x - start.x);
    y1 += (left - start.x) * slope;
    y2 = start.y + (right - start.x) * slope;
  }
  return Math.min(y1, y2) <= card.y + card.height && Math.max(y1, y2) >= card.y;
}

export function intersectedCards(source: string, target: string, points: readonly Point[]) {
  return [...cards].filter(([id, card]) => id !== source && id !== target &&
    points.slice(1).some((end, index) => segmentIntersectsCard(points[index], end, card))
  ).map(([id]) => id);
}

function borderToward(card: Card, other: Card): Point {
  const x = card.x + card.width / 2;
  const y = card.y + card.height / 2;
  const dx = other.x + other.width / 2 - x;
  const dy = other.y + other.height / 2 - y;
  const scale = 0.5 / Math.max(Math.abs(dx) / card.width, Math.abs(dy) / card.height);
  return { x: x + dx * scale, y: y + dy * scale };
}

function orthogonalRoute(from: Card, to: Card, [sourceHandle, targetHandle, channel]: Ports) {
  const start = portPoint(from, sourceHandle);
  const end = portPoint(to, targetHandle);
  if (channel === "feed") {
    const x = start.x + COLUMN_GAP * 0.9;
    const y = end.y - CHANNEL_OFFSET;
    return [start, { x, y: start.y }, { x, y }, { x: end.x, y }, end];
  }
  if (channel) {
    const y = start.y + (channel === "above" ? -CHANNEL_OFFSET : CHANNEL_OFFSET);
    return [start, { x: start.x, y }, { x: end.x, y }, end];
  }
  if (start.x === end.x || start.y === end.y) return [start, end];

  const gapFraction = targetHandle === "left_upper" ? RIGHT_CHANNEL_FRACTION
    : targetHandle === "left_lower" ? LEFT_CHANNEL_FRACTION : MIDDLE_CHANNEL_FRACTION;
  const x = to.x - COLUMN_GAP * (1 - gapFraction);
  return [start, { x, y: start.y }, { x, y: end.y }, end];
}

const reportedRoutes = new Set<string>();

export function edgeRoute(source: string, target: string) {
  const id = `${source}→${target}`;
  const from = cards.get(source);
  const to = cards.get(target);
  const ports = ROUTE_PORTS.get(id);
  const missingRoute = !ports || !from || !to;
  const points = from && to && from !== to
    ? ports ? orthogonalRoute(from, to, ports) : [borderToward(from, to), borderToward(to, from)]
    : [];
  const intersections = intersectedCards(source, target, points);
  const warning = missingRoute || intersections.length > 0;
  if (warning && !reportedRoutes.has(id)) {
    reportedRoutes.add(id);
    const reason = missingRoute ? "has no configured route" : "has an invalid route";
    const crosses = intersections.length ? ` (crosses ${intersections.join(", ")})` : "";
    console.error(`Canvas edge ${id} ${reason}${crosses}`);
  }
  return { sourceHandle: ports?.[0], targetHandle: ports?.[1], points, warning };
}

export function roundedPath(points: readonly Point[]) {
  const coordinates = ({ x, y }: Point) => `${x} ${y}`;
  const toward = (corner: Point, side: Point, radius: number) => ({
    x: corner.x + Math.sign(side.x - corner.x) * radius,
    y: corner.y + Math.sign(side.y - corner.y) * radius,
  });
  const distance = (a: Point, b: Point) => Math.abs(a.x - b.x) + Math.abs(a.y - b.y);
  return points.map((point, index) => {
    if (index === 0) return `M ${coordinates(point)}`;
    if (index === points.length - 1) return `L ${coordinates(point)}`;
    const before = points[index - 1];
    const after = points[index + 1];
    const radius = Math.min(CORNER_RADIUS, distance(point, before) / 2, distance(point, after) / 2);
    return `L ${coordinates(toward(point, before, radius))} Q ${coordinates(point)} ${coordinates(toward(point, after, radius))}`;
  }).join(" ");
}

export function focusViewport(selected: string, neighbors: Iterable<string>, width: number, height: number) {
  if (!Object.hasOwn(POSITIONS, selected)) return undefined;
  const card = POSITIONS[selected];
  const group = [card, ...Array.from(neighbors).filter((id) => Object.hasOwn(POSITIONS, id)).map((id) => POSITIONS[id])];
  const left = Math.min(...group.map(({ x }) => x));
  const right = Math.max(...group.map(({ x }) => x)) + CARD_WIDTH;
  const top = Math.min(...group.map(({ y }) => y));
  const bottom = Math.max(...group.map(({ y }) => y)) + CARD_HEIGHT;
  const centerY = card.y + CARD_HEIGHT / 2;
  const centeredHeight = 2 * Math.max(centerY - top, bottom - centerY);
  const fitZoom = Math.min(width / (right - left), height / centeredHeight) / (1 + FIT_PADDING);
  const zoom = Math.max(FOCUS_MIN_ZOOM, Math.min(FIT_MAX_ZOOM, fitZoom));
  const centerX = fitZoom >= FOCUS_MIN_ZOOM ? (left + right) / 2 : card.x + CARD_WIDTH / 2;
  return { x: width / 2 - centerX * zoom, y: height / 2 - centerY * zoom, zoom };
}
