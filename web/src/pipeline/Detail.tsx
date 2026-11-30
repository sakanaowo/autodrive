// Middle area: the selected node. A data node shows its data; a process node shows its steps, and the
// selected step as Vào -> Làm gì -> Ra -> Dùng cho with the picture of that step on the clip.
// An input / output with a quick view opens a card of its data at the cursor; "Làm gì" opens the method.
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type RefObject } from "react";
import type { Graph, GraphNode, Io, Step } from "../api";
import { Popover } from "./Popover";
import { HowCard, IoPreview, previewFile } from "./Preview";
import { NodeVisual, StepVisual, type Ctx } from "./Visuals";

type Props = {
  graph: Graph;
  node: GraphNode;
  stepNo?: string;
  ctx: Ctx;
  run?: string;
  onSelect: (node: string, step?: string) => void;
  onNote: (id: string) => void;
};

function refLabel(graph: Graph, ref: string): string {
  const [nid, no] = ref.split(".");
  const n = graph.nodes.find((x) => x.id === nid);
  if (!n) return ref;
  if (!no) return n.label;
  const s = n.steps.find((x) => x.no === no);
  return `${n.label.replace("Quy trình ", "")}, bước ${no}${s ? ` ${s.name}` : ""}`;
}

type Pop = { key: string; anchor: DOMRect; io?: Io };

/** The step that makes an input: a step that feeds this one and lists the same quick-view ref among its outputs. */
function producer(graph: Graph, here: string, io: Io): string | null {
  if (!io.ref) return null;
  for (const n of graph.nodes)
    for (const st of n.steps)
      if (st.feeds.includes(here) && st.outputs.some((o) => o.ref === io.ref)) return `${n.id}.${st.no}`;
  return null;
}

type IoListProps = {
  items: Io[];
  side: string;
  pop: Pop | null;
  toggle: (key: string, el: Element, io?: Io) => void;
  from?: (io: Io) => string | null; // inputs: the step that made it
  graph: Graph;
  here?: string; // id of the node shown, to write "bước N" for its own steps
  onSelect: Props["onSelect"];
};

function IoList({ items, side, pop, toggle, from, graph, here, onSelect }: IoListProps) {
  return (
    <ul>
      {items.map((x, i) => {
        const key = `${side}${i}`;
        const src = from?.(x);
        return (
          <li key={key}>
            {x.ref ? (
              <button className="iolink" data-pop-trigger aria-expanded={pop?.key === key} onClick={(e) => toggle(key, e.currentTarget, x)}>
                {x.text}
              </button>
            ) : (
              x.text
            )}
            {src && (
              <button className="iosrc" title={`mở bước tạo ra mục này: ${refLabel(graph, src)}`} onClick={() => onSelect(src.split(".")[0], src.split(".")[1])}>
                từ {src.split(".")[0] === here ? `bước ${src.split(".")[1]}` : refLabel(graph, src).split(" bước ")[0] + " bước " + src.split(".")[1]}
              </button>
            )}
          </li>
        );
      })}
    </ul>
  );
}

type CardProps = { graph: Graph; node: GraphNode; step: Step; ctx: Ctx; run?: string; onSelect: Props["onSelect"]; onNote: Props["onNote"] };

function StepCard({ graph, node, step, ctx, run, onSelect, onNote }: CardProps) {
  const [pop, setPop] = useState<Pop | null>(null);
  const close = useCallback(() => setPop(null), []);
  const toggle = (key: string, el: Element, io?: Io) => setPop((p) => (p?.key === key ? null : { key, anchor: el.getBoundingClientRect(), io }));
  const t = ctx.t.toFixed(2);
  return (
    <div className={`stepcard${step.todo ? " todo" : ""}`}>
      <div className="io4">
        <div className="io-col">
          <h4>Input</h4>
          <IoList items={step.inputs} side="in" pop={pop} toggle={toggle} graph={graph} here={node.id} onSelect={onSelect} from={(io) => producer(graph, `${node.id}.${step.no}`, io)} />
        </div>
        <div className="io-arrow" aria-hidden="true">
          →
        </div>
        <div className="io-col does">
          <h4>Làm gì</h4>
          <button className="does-btn" data-pop-trigger aria-expanded={pop?.key === "how"} onClick={(e) => toggle("how", e.currentTarget)}>
            {step.does} <span className="more">chi tiết cách làm</span>
          </button>
          {step.view === "coc" && run && <p className="muted small">Nhãn của lần chạy {run}.</p>}
        </div>
        <div className="io-arrow" aria-hidden="true">
          →
        </div>
        <div className="io-col">
          <h4>Output</h4>
          <IoList items={step.outputs} side="out" pop={pop} toggle={toggle} graph={graph} onSelect={onSelect} />
          {step.todo && <p className="io-stat">bên train làm</p>}
        </div>
        <div className="io-arrow" aria-hidden="true">
          →
        </div>
        <div className="io-col">
          <h4>Dùng cho</h4>
          {step.feeds.length ? (
            <ul className="feeds">
              {step.feeds.map((f) => {
                const [nid, no] = f.split(".");
                return (
                  <li key={f}>
                    <button className="link" onClick={() => onSelect(nid, no)}>
                      {refLabel(graph, f)}
                    </button>
                  </li>
                );
              })}
            </ul>
          ) : (
            <p className="muted">{node.ext_out ?? "bên train"}</p>
          )}
        </div>
      </div>
      {pop?.io && (
        <Popover anchor={pop.anchor} title={pop.io.text} sub={`${previewFile(pop.io.ref ?? "", ctx) ?? ""} tại con trỏ ${t} s; kéo dải thời gian để đổi`} onClose={close}>
          <IoPreview io={pop.io} ctx={ctx} />
        </Popover>
      )}
      {pop?.key === "how" && (
        <Popover anchor={pop.anchor} title={`Cách làm: bước ${step.no} ${step.name}`} sub={`${node.label}; tham số là giá trị clip / lần chạy này đã dùng`} onClose={close}>
          <HowCard does={step.does} how={step.how} onNote={node.note ? () => onNote(node.id) : undefined} />
        </Popover>
      )}
      <StepVisual view={step.view} ctx={ctx} />
    </div>
  );
}

/**
 * Switching node or step must not move the page. When the new content is shorter than the scroll position
 * needs, the panel keeps just the missing height below it (out of view), dropped once the user scrolls up.
 */
function useKeepScroll(ref: RefObject<HTMLElement | null>, key: string) {
  const last = useRef(window.scrollY);
  const extra = useRef(0);
  useEffect(() => {
    const onScroll = () => {
      last.current = window.scrollY;
      const el = ref.current;
      if (!extra.current || !el) return;
      if (window.scrollY + window.innerHeight <= document.documentElement.scrollHeight - extra.current) {
        el.style.minHeight = "";
        extra.current = 0;
      }
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, [ref]);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const want = last.current;
    el.style.minHeight = "";
    extra.current = 0;
    const missing = want + window.innerHeight - document.documentElement.scrollHeight;
    if (missing > 0) {
      el.style.minHeight = `${el.offsetHeight + missing}px`;
      extra.current = missing;
    }
    if (Math.abs(window.scrollY - want) > 1) window.scrollTo(0, want);
  }, [ref, key]);
}

/** Previous / next step of the same process, so a reader can walk the steps in order. */
function StepNav({ node, step, onSelect }: { node: GraphNode; step: Step; onSelect: Props["onSelect"] }) {
  const i = node.steps.findIndex((s) => s.no === step.no);
  const prev = node.steps[i - 1];
  const next = node.steps[i + 1];
  return (
    <nav className="stepnav" aria-label="Bước trước / sau">
      <button className="btn quiet" disabled={!prev} onClick={() => prev && onSelect(node.id, prev.no)} title={prev ? `Bước ${prev.no}: ${prev.name}` : undefined}>
        Bước trước
      </button>
      <span className="muted small">
        {i + 1} / {node.steps.length}
      </span>
      <button className="btn quiet" disabled={!next} onClick={() => next && onSelect(node.id, next.no)} title={next ? `Bước ${next.no}: ${next.name}` : undefined}>
        Bước sau
      </button>
    </nav>
  );
}

export function Detail({ graph, node, stepNo, ctx, run, onSelect, onNote }: Props) {
  const stats = graph.stats?.[node.id];
  const step = node.steps.find((s) => s.no === stepNo) ?? node.steps[0];
  const panel = useRef<HTMLElement>(null);
  useKeepScroll(panel, `${node.id}.${step?.no ?? ""}`);
  return (
    <section ref={panel} className="panel detail" aria-label={node.label}>
      <header className={`dhead ${node.kind}`}>
        <p className="crumb">
          <span className={`dot ${node.kind}`} />
          {node.label}
          {stats?.badge && <span className={`badge ${stats.badge_kind}`}>{stats.badge}</span>}
          {node.note && (
            <button className="link small" onClick={() => onNote(node.id)}>
              note vault
            </button>
          )}
        </p>
        {node.kind === "process" && step ? (
          <div className="steptitle">
            <h2>
              <span className="sno">{step.no}</span>
              {step.name}
            </h2>
            <StepNav node={node} step={step} onSelect={onSelect} />
            {step.why && <p className="what">{step.why}</p>}
          </div>
        ) : (
          <div className="steptitle">
            <h2>{node.label}</h2>
            <p className="what">{node.what}</p>
          </div>
        )}
      </header>
      {node.kind === "process" && step && (
        <>
          {stats?.callout && (!stats.callout_step || stats.callout_step === step?.no) && (
            <div className={`pcall ${stats.badge_kind}`}>{stats.callout}</div>
          )}
          <StepCard key={`${node.id}.${step.no}`} graph={graph} node={node} step={step} ctx={ctx} run={run} onSelect={onSelect} onNote={onNote} />
        </>
      )}
      {node.kind === "data" && (
        <>
          {stats && stats.lines.length > 0 && <p className="dstats">{stats.lines.join("; ")}</p>}
          <NodeVisual view={node.view} ctx={ctx} />
        </>
      )}
      {node.kind === "todo" && <p className="muted">Chưa làm.</p>}
    </section>
  );
}
