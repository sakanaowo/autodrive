// Route map: the pipeline as one vertical line, in the order and groups of the vault canvas. The first group
// (preprocessing) and nodes outside a group (split) sit on the trunk; every later canvas group (Phase 0/1/2,
// Training) is a branch beside it. The selected node reads as a road sign plate; a selected process unfolds its numbered steps underneath.
import type { Graph, GraphNode, NodeStat } from "../api";

type Props = {
  graph: Graph;
  node: string;
  step?: string;
  onSelect: (node: string, step?: string) => void;
  onNote: (id: string) => void;
};

export type StopState = "todo" | "missing" | "error" | "warn" | "done";

/** The state a station shows on the map, from what the server counted for this clip / run. */
export function stopState(node: GraphNode, stat: NodeStat | undefined): StopState {
  // TODO(human): decide which state wins when a node has several signals at once.
  return node.kind === "todo" ? "todo" : ((stat?.status as StopState | undefined) ?? "missing");
}

const STATE_TEXT: Record<StopState, string> = {
  todo: "chưa làm",
  missing: "chưa có dữ liệu",
  error: "có lỗi",
  warn: "cần người xem",
  done: "",
};

type Section = { group: string | null; label: string | null; nodes: GraphNode[] };

/** Consecutive nodes of one canvas group form a branch; nodes without a group sit on the trunk. */
function sections(graph: Graph): Section[] {
  const label = Object.fromEntries((graph.groups ?? []).map((g) => [g.id, g.label]));
  const out: Section[] = [];
  for (const n of graph.nodes) {
    const last = out[out.length - 1];
    if (last && last.group === n.group) last.nodes.push(n);
    else out.push({ group: n.group, label: n.group ? (label[n.group] ?? n.group) : null, nodes: [n] });
  }
  return out;
}

function Stop({ n, graph, selected, step, onSelect, onNote }: { n: GraphNode; graph: Graph; selected: boolean } & Omit<Props, "graph" | "node">) {
  const stat = graph.stats?.[n.id];
  const state = stopState(n, stat);
  const line = n.kind === "process" ? `${n.steps.length} bước` : n.kind === "todo" ? n.what : (stat?.lines[0] ?? "");
  return (
    <li className={`stop ${n.kind} st-${state}${selected ? " on" : ""}`}>
      <i className="mark" aria-hidden="true" />
      <div className="stop-body">
        <button className="plate" aria-current={selected ? "page" : undefined} onClick={() => onSelect(n.id)}>
          {n.label}
        </button>
        <div className="stop-meta">
          {line && <span className="stop-line">{line}</span>}
          {stat?.badge && <span className={`badge ${stat.badge_kind}`}>{stat.badge}</span>}
          {STATE_TEXT[state] && state !== "todo" && !stat?.badge && <span className={`stop-state ${state}`}>{STATE_TEXT[state]}</span>}
          {selected && n.note && (
            <button className="link small" onClick={() => onNote(n.id)}>
              note
            </button>
          )}
        </div>
        {selected && n.kind === "process" && (
          <ol className="substops">
            {n.steps.map((s) => {
              const st = stat?.steps[s.no];
              const on = s.no === (step ?? n.steps[0]?.no);
              return (
                <li key={s.no}>
                  <button
                    className={`substop${on ? " on" : ""}${st?.bad ? " bad" : st?.warn ? " warn" : ""}${s.todo ? " todo" : ""}`}
                    aria-current={on ? "step" : undefined}
                    onClick={() => onSelect(n.id, s.no)}
                  >
                    <span className="sn">{s.no}</span>
                    <span className="sname">{s.name}</span>
                    <span className="sstat">{s.todo ? "chưa làm" : (st?.text ?? "")}</span>
                  </button>
                </li>
              );
            })}
          </ol>
        )}
      </div>
    </li>
  );
}

export function RouteMap({ graph, node, step, onSelect, onNote }: Props) {
  return (
    <nav className="route" aria-label="Sơ đồ pipeline">
      {sections(graph).map((sec, i) => (
        <section key={`${sec.group ?? "trunk"}-${i}`} className={`route-sec ${sec.group && i > 0 ? "branch" : "trunk"}${sec.nodes.every((n) => n.kind === "todo") ? " todo" : ""}`}>
          {sec.label && <h3 className="route-group">{sec.label}</h3>}
          <ol className="stops">
            {sec.nodes.map((n) => (
              <Stop key={n.id} n={n} graph={graph} selected={n.id === node} step={step} onSelect={onSelect} onNote={onNote} />
            ))}
          </ol>
        </section>
      ))}
      <p className="route-key">
        <span>
          <i className="mk data" /> dữ liệu
        </span>
        <span>
          <i className="mk process" /> quy trình
        </span>
        <span>
          <i className="mk todo" /> chưa làm
        </span>
      </p>
    </nav>
  );
}
