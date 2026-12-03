import { useCallback, useEffect, useMemo, type CSSProperties } from "react";
import {
  BaseEdge, ControlButton, Controls, MarkerType, ReactFlow, useReactFlow, useStore,
  type Edge, type EdgeProps, type Node, type NodeChange, type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { NodeStatus, PipelineGraph, PipelineLaneId, RunReport } from "../api";
import { useT } from "../i18n";
import { nodeStatusKey } from "../panel/export_display";
import NodeCard, { CardHandle, PipelineIcon, type StepNode } from "./NodeCard";
import {
  CARD_HEIGHT, CARD_WIDTH, FIT_MAX_ZOOM, FIT_PADDING, FOCUS_MIN_ZOOM, GRAPH_HEIGHT, LANES, LANE_LABEL_WIDTH, LANE_WIDTH,
  PLACEHOLDER_HEIGHT, PLACEHOLDER_POSITIONS, PLACEHOLDER_WIDTH, POSITIONS, TRAINING_SINKS,
  directNeighbors, drawnEdges, edgeRoute, focusViewport, roundedPath, type Point,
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
type CanvasEdge = Edge<{ points: Point[] }, "dependency">;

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
  const text = t(label);
  const training = label === "sink.training";
  return (
    <div className="pipeline-placeholder" title={text} role="group" aria-label={text}>
      <span>{training ? t("sink.training_short") : text}</span>
      <CardHandle port="left" />
    </div>
  );
}

function Dependency({ id, data, markerEnd, style }: EdgeProps<CanvasEdge>) {
  if (!data) return null;
  const path = roundedPath(data.points);
  return <BaseEdge id={id} path={path} markerEnd={markerEnd} style={style} interactionWidth={0} />;
}

const NODE_TYPES = { step: NodeCard, lane: Lane, placeholder: Placeholder };
const EDGE_TYPES = { dependency: Dependency };
const FIT_VIEW_OPTIONS = { padding: FIT_PADDING, maxZoom: FIT_MAX_ZOOM };
const CANVAS_STYLE = {
  "--pipeline-aspect": `${LANE_WIDTH} / ${GRAPH_HEIGHT}`,
  "--pipeline-lane-label-width": `${LANE_LABEL_WIDTH}px`,
} as CSSProperties;
const PASSIVE_NODE = {
  selectable: false,
  focusable: false,
  domAttributes: { "aria-describedby": undefined, "aria-roledescription": undefined },
};
const ICONS = ["api", "human", "export"] as const;
const STATUSES: NodeStatus[] = ["run", "reuse", "running", "failed", "not_run", "waiting_human"];

function fixedSize(width: number, height: number) {
  // Selection replaces the controlled nodes, so give React Flow their known dimensions for fitView.
  return { width, height, measured: { width, height } };
}

function CanvasControls({ selected, neighbors }: { selected: string | null; neighbors: string[] }) {
  const t = useT();
  const { fitView, setViewport, viewportInitialized } = useReactFlow();
  const width = useStore((state) => state.width);
  const height = useStore((state) => state.height);

  const fit = useCallback(() => {
    if (!viewportInitialized || width <= 0 || height <= 0) return;
    const focus = selected ? focusViewport(selected, neighbors, width, height) : undefined;
    if (focus) void setViewport(focus);
    else void fitView(FIT_VIEW_OPTIONS);
  }, [fitView, setViewport, viewportInitialized, width, height, selected, neighbors]);

  useEffect(() => {
    fit();
  }, [fit]);

  const fitLabel = t("canvas.fit_view");
  return (
    <Controls
      aria-label={t("canvas.controls")}
      position="top-right"
      orientation="horizontal"
      showInteractive={false}
      showFitView={false}
    >
      <ControlButton onClick={fit} title={fitLabel} aria-label={fitLabel}>
        <svg viewBox="0 0 16 16" aria-hidden="true">
          <path d="M1 6V1h5v1.5H2.5V6zm9-5h5v5h-1.5V2.5H10zm5 9v5h-5v-1.5h3.5V10zm-9 5H1v-5h1.5v3.5H6z" />
        </svg>
      </ControlButton>
    </Controls>
  );
}

function positionedSteps(graph: PipelineGraph) {
  return graph.nodes.flatMap((step) => {
    const position = Object.hasOwn(POSITIONS, step.id) ? POSITIONS[step.id] : undefined;
    if (position) return [{ step, position }];
    console.warn(`Missing canvas position for step ${step.id}`);
    return [];
  });
}

function CanvasLegend({ showStatuses, hasSelection }: { showStatuses: boolean; hasSelection: boolean }) {
  const t = useT();
  return (
    <div className="pipeline-legend">
      <div className="pipeline-legend-row">
        <ul className="pipeline-legend-list">
          {ICONS.map((kind) => (
            <li key={kind}><PipelineIcon kind={kind} />{t(`legend.${kind}`)}</li>
          ))}
          <li><span className="pipeline-legend-dashed" aria-hidden="true" />{t("legend.out_of_scope")}</li>
          <li>{t("legend.standardized_clip")}</li>
        </ul>
        {hasSelection && (
          <ul className="pipeline-legend-list">
            <li><span className="pipeline-legend-input" aria-hidden="true" />{t("legend.input")}</li>
            <li><span className="pipeline-legend-consumer" aria-hidden="true" />{t("legend.consumer")}</li>
          </ul>
        )}
      </div>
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
  const dependencies = graph.edges;
  const visibleDependencies = useMemo(() => drawnEdges(dependencies), [dependencies]);
  const { inputs, consumers } = useMemo(() => directNeighbors(dependencies, selected), [dependencies, selected]);
  const neighbors = useMemo(() => [...new Set([...inputs, ...consumers])], [inputs, consumers]);
  const sinks = useMemo(() => graph.sinks.flatMap(({ lane }) => (
    lane === "phase1" || lane === "phase2" ? [TRAINING_SINKS[lane]] : []
  )), [graph.sinks]);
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
    const placeholders: PlaceholderNode[] = ["phase0_placeholder", ...sinks.map(({ id }) => id)].map((id) => ({
      ...PASSIVE_NODE,
      id,
      type: "placeholder",
      position: PLACEHOLDER_POSITIONS[id],
      ...fixedSize(PLACEHOLDER_WIDTH, PLACEHOLDER_HEIGHT),
      data: { label: id === "phase0_placeholder" ? "pipeline.not_implemented" : "sink.training" },
    }));
    const steps: StepNode[] = placed.map(({ step, position }) => {
      const nodeReport = report?.nodes[step.id];
      const status = nodeReport ? ` ${t(nodeStatusKey(nodeReport.status, step.kind === "export"))}` : "";
      const relation = inputs.has(step.id) ? "input" : consumers.has(step.id) ? "consumer" : undefined;
      const description = [
        relation && t(`legend.${relation}`),
        nodeReport?.error && t("panel.result_unreadable"),
      ].filter(Boolean).join(". ");
      return {
        id: step.id,
        type: "step",
        position,
        ...fixedSize(CARD_WIDTH, CARD_HEIGHT),
        selected: step.id === selected,
        data: { step, report: nodeReport, relation },
        ariaLabel: `${step.id} ${t(`node.${step.id}.name`)}${status}`,
        ariaRole: "button",
        domAttributes: {
          "aria-pressed": step.id === selected,
          "aria-roledescription": undefined,
          "aria-description": description || undefined,
        },
      };
    });
    return [...lanes, ...placeholders, ...steps];
  }, [graph.lanes, placed, sinks, report, selected, inputs, consumers, t]);

  const edges = useMemo<CanvasEdge[]>(() => [
    ...visibleDependencies.map(({ source, target }) => ({ source, target, training: false })),
    ...sinks.filter(({ source }) => stepIds.has(source)).map(({ source, id }) => ({ source, target: id, training: true })),
  ].flatMap<CanvasEdge>(({ source, target, training }) => {
      const highlighted = source === selected || target === selected;
      const { points, warning, ...handles } = edgeRoute(source, target);
      if (!points.length) return [];
      const stroke = warning ? "var(--warn)" : highlighted ? "var(--accent)" : "var(--muted)";
      return [{
        ...handles,
        id: `${source}:${target}`,
        source,
        target,
        type: "dependency",
        data: { points },
        selectable: false,
        ariaLabel: t("canvas.dependency", { source, target: training ? t("sink.training") : target }),
        zIndex: highlighted || warning ? 1 : 0,
        style: {
          stroke, opacity: highlighted || warning ? 1 : 0.74, strokeWidth: highlighted || warning ? 2.8 : 1.8,
          strokeDasharray: training || warning ? "5 5" : undefined, strokeLinejoin: "round",
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: stroke,
          markerUnits: "userSpaceOnUse",
          width: highlighted ? 23 : 20,
          height: highlighted ? 23 : 20,
        },
      }];
    }), [visibleDependencies, selected, sinks, stepIds, t]);

  function onNodesChange(changes: NodeChange<CanvasNode>[]) {
    const selection = changes.filter((change) => change.type === "select");
    const next = selection.find((change) => change.selected);
    if (next) onSelect(next.id);
    else if (selection.some((change) => change.id === selected)) onSelect(null);
  }

  return (
    <section className="pipeline-canvas" style={CANVAS_STYLE} aria-label={t("canvas.label")}>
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
          minZoom={selected ? FOCUS_MIN_ZOOM : 0.12}
          fitView={selected === null}
          fitViewOptions={FIT_VIEW_OPTIONS}
          proOptions={{ hideAttribution: true }}
          ariaLabelConfig={{
            "node.a11yDescription.default": t("canvas.select_step"),
            "controls.zoomIn.ariaLabel": t("canvas.zoom_in"),
            "controls.zoomOut.ariaLabel": t("canvas.zoom_out"),
          }}
        >
          <CanvasControls selected={selected} neighbors={neighbors} />
        </ReactFlow>
      </div>
      <CanvasLegend showStatuses={report !== undefined} hasSelection={selected !== null} />
    </section>
  );
}
