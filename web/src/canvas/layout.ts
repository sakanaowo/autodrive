import { Position, type XYPosition } from "@xyflow/react";
import type { PipelineLaneId } from "../api";

export const CARD_WIDTH = 174;
export const CARD_HEIGHT = 120;
export const LANE_WIDTH = 1496;

export const LANES: Record<PipelineLaneId, { y: number; height: number }> = {
  phase0: { y: 0, height: 84 },
  preprocess: { y: 96, height: 296 },
  phase1: { y: 414, height: 152 },
  phase2: { y: 588, height: 296 },
};

const column = (index: number) => 206 + index * 220;
const row = (lane: PipelineLaneId, columnIndex: number, rowIndex = 0): XYPosition => ({
  x: column(columnIndex),
  y: LANES[lane].y + 16 + rowIndex * 144,
});

export const POSITIONS: Record<string, XYPosition> = {
  raw: row("preprocess", 0),
  T1: row("preprocess", 1),
  T2: row("preprocess", 2),
  T3: row("preprocess", 1, 1),
  T3e: row("preprocess", 3, 1),
  T4: row("preprocess", 2, 1),
  "P1.1": row("phase1", 2),
  "P1.2": row("phase1", 3),
  E1: row("phase1", 4),
  "P2.1": row("phase2", 0),
  "P2.2": row("phase2", 1),
  "P2.3": row("phase2", 2),
  "P2.4": row("phase2", 2, 1),
  "P2.5": row("phase2", 3, 1),
  E2: row("phase2", 4, 1),
};

export const PHASE0_PLACEHOLDER = { x: column(0), y: 17 };
export const TRAINING_SINKS: Partial<Record<PipelineLaneId, XYPosition>> = {
  phase1: { x: column(5), y: POSITIONS.E1.y + 35 },
  phase2: { x: column(5), y: POSITIONS.E2.y + 35 },
};

export const PORTS = [
  { type: "source", position: Position.Right },
  { type: "source", position: Position.Bottom },
  { type: "target", position: Position.Left },
  { type: "target", position: Position.Top },
  { type: "target", position: Position.Bottom },
] as const;

const PORT_SIZE = 6;
const portOrigins = {
  [Position.Left]: { x: 0, y: CARD_HEIGHT / 2 },
  [Position.Right]: { x: CARD_WIDTH, y: CARD_HEIGHT / 2 },
  [Position.Top]: { x: CARD_WIDTH / 2, y: 0 },
  [Position.Bottom]: { x: CARD_WIDTH / 2, y: CARD_HEIGHT },
};

// Supply initial handle bounds so arrows can render before the cards are measured.
export const CARD_HANDLES = PORTS.map(({ type, position }) => ({
  id: position,
  type,
  position,
  x: portOrigins[position].x - PORT_SIZE / 2,
  y: portOrigins[position].y - PORT_SIZE / 2,
  width: PORT_SIZE,
  height: PORT_SIZE,
}));

interface EdgeRoute {
  sourceHandle: Position;
  targetHandle: Position;
  channel?: { x?: number; y: number };
}

// Long dependencies use the gaps between columns and rows to clear intervening cards.
const channel = (x: number | undefined, y: number): EdgeRoute => ({
  sourceHandle: x === undefined ? Position.Bottom : Position.Right,
  targetHandle: Position.Top,
  channel: { x, y },
});
const EDGE_ROUTES: Record<string, EdgeRoute> = {
  "T1:P1.1": channel(612, 403),
  "T1:P2.1": channel(612, 577),
  "T1:P2.2": channel(612, 577),
  "T1:P2.3": channel(612, 577),
  "T1:P2.5": channel(612, 736),
  "T2:P2.1": channel(830, 592),
  "T2:P2.2": channel(830, 592),
  "T3:T3e": {
    sourceHandle: Position.Bottom,
    targetHandle: Position.Bottom,
    channel: { y: 388 },
  },
  "T3:P2.1": channel(undefined, 568),
  "T4:P1.1": { sourceHandle: Position.Bottom, targetHandle: Position.Top },
  "T4:P2.5": channel(851, 730),
  "P1.1:E1": {
    sourceHandle: Position.Bottom,
    targetHandle: Position.Bottom,
    channel: { y: 562 },
  },
  "P2.2:P2.5": channel(undefined, 742),
};
const DEFAULT_ROUTE: EdgeRoute = { sourceHandle: Position.Right, targetHandle: Position.Left };

export function edgeRoute(source: string, target: string): EdgeRoute {
  return EDGE_ROUTES[`${source}:${target}`] ?? DEFAULT_ROUTE;
}
