// Compact pipeline graph (React Flow): main flow on one row, the B branch below. Click a node to show
// its data underneath. Layout comes from the server description; nothing is draggable or editable.
import { useMemo } from "react";
import { Handle, MarkerType, Position, ReactFlow, type Edge, type Node, type NodeProps } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { Graph, GraphNode, NodeStat } from "../api";

const NODE_W = 180;
const NODE_H = 66;

type CardData = { node: GraphNode; stat?: NodeStat; selected: boolean; onNote: (id: string) => void };
type CardNode = Node<CardData, "card">;

const SIDES = [
  ["t", Position.Top],
  ["b", Position.Bottom],
  ["l", Position.Left],
  ["r", Position.Right],
] as const;

function Card({ data }: NodeProps<CardNode>) {
  const { node, stat, selected, onNote } = data;
  const status = node.kind === "todo" ? "todo" : (stat?.status ?? "missing");
  const line = node.kind === "process" ? `${node.steps.length} bước` : node.kind === "todo" ? node.what : (stat?.lines[0] ?? "");
  return (
    <div className={`card ${node.kind} st-${status}${selected ? " on" : ""}`} style={{ width: NODE_W, minHeight: NODE_H }}>
      {SIDES.map(([id, pos]) => (
        <Handle key={`s${id}`} type="source" position={pos} id={`s${id}`} />
      ))}
      {SIDES.map(([id, pos]) => (
        <Handle key={`t${id}`} type="target" position={pos} id={`t${id}`} />
      ))}
      <div className="nt">
        <span className="dot" />
        <span className="nlabel">{node.label}</span>
      </div>
      <div className="nl">{line}</div>
      {stat?.badge && <span className={`badge nbadge ${stat.badge_kind}`}>{stat.badge}</span>}
      {status === "missing" && <div className="nstatus">chưa có dữ liệu</div>}
      {status === "error" && <div className="nstatus error">có lỗi</div>}
      {node.note && (
        <button
          className="nb nodrag"
          title="Mở note vault"
          onClick={(e) => {
            e.stopPropagation();
            onNote(node.id);
          }}
        >
          note
        </button>
      )}
    </div>
  );
}

const nodeTypes = { card: Card };

type Props = { graph: Graph; selected?: string; onSelect: (id: string) => void; onNote: (id: string) => void };

export function GraphView({ graph, selected, onSelect, onNote }: Props) {
  const nodes: CardNode[] = useMemo(
    () =>
      graph.nodes.map((n) => ({
        id: n.id,
        type: "card",
        position: { x: n.pos[0], y: n.pos[1] },
        data: { node: n, stat: graph.stats?.[n.id], selected: n.id === selected, onNote },
      })),
    [graph, selected, onNote],
  );
  const edges: Edge[] = useMemo(() => {
    const pos = Object.fromEntries(graph.nodes.map((n) => [n.id, n.pos]));
    return graph.edges.map((e) => {
      const dx = pos[e.target][0] - pos[e.source][0];
      const dy = pos[e.target][1] - pos[e.source][1];
      const [a, b] = Math.abs(dx) > NODE_W / 2 ? (dx > 0 ? ["r", "l"] : ["l", "r"]) : dy > 0 ? ["b", "t"] : ["t", "b"];
      const color = e.todo ? "#9EA4A8" : "#B98F8B";
      return {
        id: `${e.source}-${e.target}`,
        source: e.source,
        target: e.target,
        sourceHandle: `s${a}`,
        targetHandle: `t${b}`,
        style: { stroke: color, strokeWidth: 1.8, strokeDasharray: e.todo ? "5 5" : undefined },
        markerEnd: { type: MarkerType.ArrowClosed, color, width: 16, height: 16 },
      };
    });
  }, [graph]);

  return (
    <div className="canvas" aria-label="Sơ đồ pipeline">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        onNodeClick={(_, n) => onSelect(n.id)}
        nodesDraggable={false}
        nodesConnectable={false}
        edgesFocusable={false}
        panOnScroll={false}
        zoomOnScroll={false}
        preventScrolling={false}
        fitView
        fitViewOptions={{ padding: 0.04 }}
        minZoom={0.3}
        maxZoom={1.4}
      >
        <div className="legend">
          <span>
            <i className="lg data" />
            dữ liệu
          </span>
          <span>
            <i className="lg process" />
            quy trình
          </span>
          <span>
            <i className="lg todo" />
            chưa làm
          </span>
        </div>
      </ReactFlow>
    </div>
  );
}
