import { useEffect, useMemo } from "react";
import {
  BaseEdge, Controls, MarkerType, ReactFlow, getSmoothStepPath, useReactFlow, useStore,
  type Edge, type EdgeProps, type Node, type NodeChange, type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { NodeStatus, PipelineGraph, PipelineLaneId, RunReport } from "../api";
import { useT } from "../i18n";
import NodeCard, { PipelineIcon, type StepNode } from "./NodeCard";
import {
  CARD_HANDLES, CARD_HEIGHT, CARD_WIDTH, LANES, LANE_WIDTH,
  PHASE0_PLACEHOLDER, POSITIONS, TRAINING_SINKS, edgeRoute,
} from "./layout";

interface PipelineCanvasProps {
  graph: PipelineGraph;
  report?: RunReport;
  selected: string | null;
  onSelect: (id: string | null) => void;
}

type LaneNode = Node<{ lane: PipelineLaneId }, "lane">;
type PlaceholderNode = Node<{ label: string }, "placeholder">;
type CanvasNode = StepNode | LaneNode | PlaceholderNode;
type CanvasEdge = Edge<{ channel?: { x?: number; y: number } }, "dependency">;

function Lane({ data: { lane } }: NodeProps<LaneNode>) {
  const t = useT();
  return (
    <div className="pipeline-lane">
      <div className="pipeline-lane-label">
        <h2>{t(`lane.${lane}.name`)}</h2>
        <p>{t(`lane.${lane}.goal`)}</p>
      </div>
    </div>
  );
}

function Placeholder({ data: { label } }: NodeProps<PlaceholderNode>) {
  const t = useT();
  return <div className="pipeline-placeholder">{t(label)}</div>;
}

function Dependency({ id, data, markerEnd, style, ...points }: EdgeProps<CanvasEdge>) {
  const { sourceX, sourceY, targetX, targetY } = points;
  const route = data?.channel;
  const path = route
    ? `M ${sourceX} ${sourceY} H ${route.x ?? sourceX} V ${route.y} H ${targetX} V ${targetY}`
    : getSmoothStepPath({ ...points, offset: 10, borderRadius: 8 })[0];
  return <BaseEdge id={id} path={path} markerEnd={markerEnd} style={style} interactionWidth={0} />;
}

const NODE_TYPES = { step: NodeCard, lane: Lane, placeholder: Placeholder };
const EDGE_TYPES = { dependency: Dependency };
const FIT_VIEW_OPTIONS = { padding: 0.06, maxZoom: 1 };
const PASSIVE_NODE = {
  selectable: false,
  focusable: false,
  domAttributes: { "aria-describedby": undefined, "aria-roledescription": undefined },
};
const ICONS = ["api", "human", "export"] as const;
const STATUSES: NodeStatus[] = ["run", "reuse", "running", "failed", "not_run", "waiting_human", "n_a"];

function fixedSize(width: number, height: number) {
  // Selection replaces the controlled nodes, so give React Flow their known dimensions for fitView.
  return { width, height, measured: { width, height } };
}

function FitOnResize() {
  const { fitView, viewportInitialized } = useReactFlow();
  const width = useStore((state) => state.width);
  const height = useStore((state) => state.height);

  useEffect(() => {
    if (viewportInitialized && width > 0 && height > 0) void fitView(FIT_VIEW_OPTIONS);
  }, [fitView, viewportInitialized, width, height]);

  return null;
}

function positionedSteps(graph: PipelineGraph) {
  return graph.nodes.flatMap((step) => {
    const position = Object.hasOwn(POSITIONS, step.id) ? POSITIONS[step.id] : undefined;
    if (position) return [{ step, position }];
    console.warn(`Missing canvas position for step ${step.id}`);
    return [];
  });
}

function CanvasLegend({ showStatuses }: { showStatuses: boolean }) {
  const t = useT();
  return (
    <div className="pipeline-legend">
      <ul className="pipeline-legend-list">
        {ICONS.map((kind) => (
          <li key={kind}><PipelineIcon kind={kind} />{t(`legend.${kind}`)}</li>
        ))}
        <li><span className="pipeline-legend-dashed" aria-hidden="true" />{t("legend.out_of_scope")}</li>
      </ul>
      {showStatuses && (
        <ul className="pipeline-legend-list">
          {STATUSES.map((status) => (
            <li key={status} className={`pipeline-status-${status}`}>
              <span className="pipeline-legend-status" aria-hidden="true" />{t(`status.${status}`)}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default function PipelineCanvas({ graph, report, selected, onSelect }: PipelineCanvasProps) {
  const t = useT();
  const placed = useMemo(() => positionedSteps(graph), [graph]);
  const stepIds = useMemo(() => new Set(placed.map(({ step }) => step.id)), [placed]);
  const nodes = useMemo<CanvasNode[]>(() => {
    const lanes: LaneNode[] = graph.lanes.map(({ id }) => ({
      ...PASSIVE_NODE,
      id: `lane_${id}`,
      type: "lane",
      data: { lane: id },
      position: { x: 0, y: LANES[id].y },
      ...fixedSize(LANE_WIDTH, LANES[id].height),
      zIndex: -1,
    }));
    const placeholders: PlaceholderNode[] = [{
      ...PASSIVE_NODE,
      id: "phase0_placeholder",
      type: "placeholder",
      position: PHASE0_PLACEHOLDER,
      ...fixedSize(CARD_WIDTH, 50),
      data: { label: "pipeline.not_implemented" },
    }];
    for (const { lane } of graph.sinks) {
      const position = TRAINING_SINKS[lane];
      if (position) {
        placeholders.push({
          ...PASSIVE_NODE,
          id: `${lane}_sink`,
          type: "placeholder",
          position,
          ...fixedSize(CARD_WIDTH, 50),
          data: { label: "sink.training" },
        });
      }
    }
    const steps: StepNode[] = placed.map(({ step, position }) => {
      const nodeReport = report?.nodes[step.id];
      const status = nodeReport ? ` ${t(`status.${nodeReport.status}`)}` : "";
      return {
        id: step.id,
        type: "step",
        position,
        ...fixedSize(CARD_WIDTH, CARD_HEIGHT),
        handles: CARD_HANDLES,
        selected: step.id === selected,
        data: { step, report: nodeReport },
        ariaLabel: `${step.id} ${t(`node.${step.id}.name`)}${status}`,
        ariaRole: "button",
        domAttributes: {
          "aria-pressed": step.id === selected,
          "aria-roledescription": undefined,
          "aria-description": nodeReport?.error ? t("panel.result_unreadable") : undefined,
        },
      };
    });
    return [...lanes, ...placeholders, ...steps];
  }, [graph, placed, report, selected, t]);

  const edges = useMemo<CanvasEdge[]>(() => graph.edges
    .filter(({ source, target }) => stepIds.has(source) && stepIds.has(target))
    .map(({ source, target }) => {
    const highlighted = source === selected || target === selected;
    const { channel, ...handles } = edgeRoute(source, target);
    const stroke = highlighted ? "var(--accent)" : "var(--text)";
    return {
      ...handles,
      id: `${source}:${target}`,
      source,
      target,
      type: "dependency",
      data: { channel },
      selectable: false,
      ariaLabel: t("canvas.dependency", { source, target }),
      zIndex: highlighted ? 1 : 0,
      style: { stroke, opacity: highlighted ? 1 : 0.25, strokeWidth: highlighted ? 2.6 : 1.5 },
      markerEnd: {
        type: MarkerType.ArrowClosed,
        color: stroke,
        markerUnits: "userSpaceOnUse",
        width: highlighted ? 14 : 12,
        height: highlighted ? 14 : 12,
      },
    };
  }), [graph, selected, stepIds, t]);

  function onNodesChange(changes: NodeChange<CanvasNode>[]) {
    const selection = changes.filter((change) => change.type === "select");
    const next = selection.find((change) => change.selected);
    if (next) onSelect(next.id);
    else if (selection.some((change) => change.id === selected)) onSelect(null);
  }

  return (
    <section className="pipeline-canvas" aria-label={t("canvas.label")}>
      <div className="pipeline-viewport">
        <ReactFlow<CanvasNode, CanvasEdge>
          nodes={nodes}
          edges={edges}
          nodeTypes={NODE_TYPES}
          edgeTypes={EDGE_TYPES}
          onNodesChange={onNodesChange}
          nodesDraggable={false}
          nodesConnectable={false}
          edgesFocusable={false}
          edgesReconnectable={false}
          deleteKeyCode={null}
          selectionKeyCode={null}
          multiSelectionKeyCode={null}
          minZoom={0.12}
          fitView
          fitViewOptions={FIT_VIEW_OPTIONS}
          proOptions={{ hideAttribution: true }}
          ariaLabelConfig={{
            "node.a11yDescription.default": t("canvas.select_step"),
            "controls.zoomIn.ariaLabel": t("canvas.zoom_in"),
            "controls.zoomOut.ariaLabel": t("canvas.zoom_out"),
            "controls.fitView.ariaLabel": t("canvas.fit_view"),
          }}
        >
          <FitOnResize />
          <Controls
            aria-label={t("canvas.controls")}
            orientation="horizontal"
            showInteractive={false}
            fitViewOptions={FIT_VIEW_OPTIONS}
          />
        </ReactFlow>
      </div>
      <CanvasLegend showStatuses={report !== undefined} />
    </section>
  );
}
