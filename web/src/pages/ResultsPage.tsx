// Results of one VLM run: what the reviewer decided, what it cost, whether the VLM's own scores agree with
// the reviewer, and where the VLM and the cut-in tracker disagree. Every mark opens its keyframe.
import { api, frameUrl, type LabelItem, type Summary, type Verdict } from "../api";
import { clipShort } from "../session";
import { VERDICT_VI } from "../views/Label";
import { LabelsTable } from "../views/SampleC";
import { useFetch } from "../util";

type Open = (clip: string, t_us: number, where?: "review" | "tracker") => void;
type VKey = Verdict | "none";

const V_ORDER: VKey[] = ["ok", "wrong", "unsure", "none"];
const V_NAME: Record<VKey, string> = { ...VERDICT_VI, none: "chưa duyệt" };
const STEPS = [
  { k: "coc", name: "viết câu CoC" },
  { k: "stage1", name: "lượt 1" },
  { k: "stage2", name: "lượt 2" },
  { k: "stage3", name: "lượt 3" },
] as const;
const GOOD = 0.7;
const usd = (v: number) => `$${v.toFixed(v < 0.1 ? 3 : 2)}`;

function Legend({ items }: { items: { name: string; cls: string }[] }) {
  return (
    <ul className="rlegend">
      {items.map((x) => (
        <li key={x.name}>
          <i className={x.cls} />
          {x.name}
        </li>
      ))}
    </ul>
  );
}

/** One row of segments, widths in proportion; a label sits inside a segment only when it fits. */
function Stack({ parts, scale }: { parts: { key: string; cls: string; v: number; label: string; title: string }[]; scale: number }) {
  return (
    <div className="rstack">
      {parts
        .filter((p) => p.v > 0)
        .map((p) => (
          <span key={p.key} className={p.cls} style={{ width: `calc(${(p.v / scale) * 100}% - 2px)` }} title={p.title}>
            <b>{p.label}</b>
          </span>
        ))}
    </div>
  );
}

function VerdictBars({ s }: { s: Summary }) {
  const rows = [
    ...s.run.clips.map((c) => ({ id: c, name: clipShort(c), items: s.labels.items.filter((i) => i.clip_id === c) })),
    { id: "all", name: "tất cả", items: s.labels.items },
  ];
  return (
    <>
      <Legend items={V_ORDER.map((v) => ({ name: V_NAME[v], cls: `v-${v}` }))} />
      <div className="rbars">
        {rows.map((r) => {
          const n = (v: VKey) => r.items.filter((i) => (i.verdict ?? "none") === v).length;
          return (
            <div key={r.id} className={`rbar${r.id === "all" ? " total" : ""}`}>
              <span className="rname">{r.name}</span>
              <Stack
                scale={r.items.length || 1}
                parts={V_ORDER.map((v) => ({ key: v, cls: `v-${v}`, v: n(v), label: String(n(v)), title: `${V_NAME[v]}: ${n(v)} nhãn` }))}
              />
              <span className="rval">{r.items.length} nhãn</span>
            </div>
          );
        })}
      </div>
    </>
  );
}

function CostBars({ s }: { s: Summary }) {
  const total = (c: Summary["cost"][number]) => STEPS.reduce((a, st) => a + c[st.k], 0);
  const max = Math.max(...s.cost.map(total), 1e-9);
  return (
    <>
      <Legend items={STEPS.map((st, i) => ({ name: st.name, cls: `c-${i + 1}` }))} />
      <div className="rbars">
        {s.cost.map((c) => (
          <div key={c.clip_id} className="rbar">
            <span className="rname">{clipShort(c.clip_id)}</span>
            <Stack scale={max} parts={STEPS.map((st, i) => ({ key: st.k, cls: `c-${i + 1}`, v: c[st.k], label: "", title: `${st.name}: ${usd(c[st.k])}` }))} />
            <span className="rval">{usd(total(c))}</span>
          </div>
        ))}
      </div>
      <table className="kftable cars rtable">
        <thead>
          <tr>
            <th>clip</th>
            {STEPS.map((st) => (
              <th key={st.k} className="num">
                {st.name}
              </th>
            ))}
            <th className="num">tổng</th>
            <th className="num">lần gọi</th>
          </tr>
        </thead>
        <tbody>
          {s.cost.map((c) => (
            <tr key={c.clip_id}>
              <td>{clipShort(c.clip_id)}</td>
              {STEPS.map((st) => (
                <td key={st.k} className="num">
                  {usd(c[st.k])}
                </td>
              ))}
              <td className="num">
                <b>{usd(total(c))}</b>
              </td>
              <td className="num">
                {c.calls}
                {c.errors ? `, ${c.errors} lỗi` : ""}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

const STAGE_NAMES = { "1": "Lượt 1: bằng chứng", "2": "Lượt 2: hành vi", "3": "Lượt 3: nguyên nhân" } as const;

/** Lowest score of each pass per label, coloured by the reviewer's verdict: do low scores find the wrong labels? */
function ScoreStrips({ items, onOpen }: { items: LabelItem[]; onOpen: Open }) {
  const W = 1000;
  const L = 150;
  const R = W - 16;
  const ROW = 44;
  const all = items.flatMap((i) => (["1", "2", "3"] as const).map((n) => i.stages[n]?.min).filter((v): v is number => v != null));
  const lo = Math.min(0.5, Math.floor((Math.min(...all, 1) - 0.05) * 10) / 10);
  const x = (v: number) => L + ((v - lo) / (1 - lo)) * (R - L);
  const H = 3 * ROW + 26;
  const ticks: number[] = [];
  for (let v = lo; v <= 1.0001; v += 0.1) ticks.push(Math.round(v * 10) / 10);
  return (
    <>
      <Legend items={V_ORDER.map((v) => ({ name: V_NAME[v], cls: `v-${v}` }))} />
      <svg className="plot rscores" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Điểm thấp nhất từng lượt của mỗi nhãn, tô màu theo kết quả duyệt">
        {ticks.map((v) => (
          <g key={v}>
            <line className="grid" x1={x(v)} x2={x(v)} y1={4} y2={3 * ROW + 4} />
            <text className="tick" x={x(v)} y={H - 6}>
              {v.toFixed(1)}
            </text>
          </g>
        ))}
        <line className="thresh" x1={x(GOOD)} x2={x(GOOD)} y1={0} y2={3 * ROW + 8} />
        {(["1", "2", "3"] as const).map((n, r) => {
          const y = 4 + r * ROW + ROW / 2;
          const placed: number[] = [];
          return (
            <g key={n}>
              <text className="lab" x={4} y={y + 4}>
                {STAGE_NAMES[n]}
              </text>
              {items.map((it) => {
                const v = it.stages[n]?.min;
                if (v == null) return null;
                // dots with the same score stack up and down instead of hiding each other
                const same = placed.filter((p) => Math.abs(p - v) < 0.012).length;
                placed.push(v);
                const dy = same === 0 ? 0 : (same % 2 ? -1 : 1) * Math.ceil(same / 2) * 9;
                return (
                  <circle
                    key={`${it.clip_id}.${it.t_us}`}
                    className={`rdot v-${it.verdict ?? "none"}`}
                    cx={x(v)}
                    cy={y + dy}
                    r={7}
                    onClick={() => onOpen(it.clip_id, it.t_us)}
                  >
                    <title>{`${clipShort(it.clip_id)}, keyframe ${(it.t_us / 1e6).toFixed(2)} s: ${v.toFixed(2)} (${V_NAME[it.verdict ?? "none"]})\n${it.coc}`}</title>
                  </circle>
                );
              })}
            </g>
          );
        })}
      </svg>
    </>
  );
}

type Dis = Summary["disagree"][number];

/** A disagreement is settled once the reviewer judged the label: the verdict says which side was right. */
const settled = (d: Dis) => d.kind === "vlm_only" && (d.verdict === "ok" || d.verdict === "wrong");

function verdictLine(d: Dis): string {
  if (d.verdict === "wrong") return "Người duyệt: Sai. Tracker đúng, không có cut-in.";
  if (d.verdict === "ok") return "Người duyệt: Đúng. Tracker bỏ sót cut-in này.";
  if (d.verdict === "unsure") return "Người duyệt: Chưa chắc. Cần xem lại.";
  return "Chưa duyệt. Cần xem lại.";
}

function DisCard({ d, onOpen }: { d: Dis; onOpen: Open }) {
  return (
    <button className={`rdis-card${settled(d) ? " done" : ""}`} onClick={() => onOpen(d.clip_id, d.t_us, d.kind === "vlm_only" ? "review" : "tracker")}>
      <img src={frameUrl(d.clip_id, "CAM_P_F", d.frame_idx, 480)} alt={`CAM_P_F lúc ${(d.t_us / 1e6).toFixed(2)} s`} loading="lazy" />
      <span className="rdis-body">
        <b>
          {clipShort(d.clip_id)}, {(d.t_us / 1e6).toFixed(2)} s
        </b>
        {d.kind === "vlm_only" ? (
          <>
            <span>Câu của VLM nhắc tới xe cắt vào; tracker không có cut-in trong cửa sổ 8 s.</span>
            <q>{d.coc}</q>
            <span className={settled(d) ? "settled" : "bad-ink"}>
              {verdictLine(d)}
              {d.note ? ` Ghi chú: ${d.note}` : ""}
            </span>
          </>
        ) : (
          <>
            <span>
              Tracker thấy xe {d.tag?.track_id ?? "?"} cắt vào ({d.tag?.start_s?.toFixed(1)}–{d.tag?.end_s?.toFixed(1)} s); không câu CoC nào trong cửa sổ nhắc tới.
            </span>
            <span className="bad-ink">Cần xem lại ở bước tracker.</span>
          </>
        )}
      </span>
    </button>
  );
}

/** Open disagreements first; the ones the reviewer already settled below, dimmed. */
function Disagreements({ s, onOpen }: { s: Summary; onOpen: Open }) {
  if (!s.disagree.length) return <p className="muted">VLM và tracker không lệch nhau ở keyframe nào.</p>;
  const open = s.disagree.filter((d) => !settled(d));
  const done = s.disagree.filter(settled);
  const key = (d: Dis) => `${d.kind}.${d.clip_id}.${d.t_us}`;
  return (
    <>
      {open.length ? (
        <div className="rdis">
          {open.map((d) => (
            <DisCard key={key(d)} d={d} onOpen={onOpen} />
          ))}
        </div>
      ) : (
        <p className="rdis-none">Không còn chỗ lệch nào cần xem: mọi chỗ lệch đều đã có kết quả duyệt.</p>
      )}
      {done.length > 0 && (
        <>
          <p className="rdis-sub">Đã duyệt ({done.length})</p>
          <div className="rdis">
            {done.map((d) => (
              <DisCard key={key(d)} d={d} onOpen={onOpen} />
            ))}
          </div>
        </>
      )}
    </>
  );
}

export function ResultsPage({ run, onOpen }: { run?: string; onOpen: Open }) {
  const r = useFetch(run ? () => api.summary(run) : null, [run]);
  if (!run) return <p className="muted">Chưa có lần chạy VLM nào (scripts/run_coc_pipeline.py).</p>;
  if (r.error) return <p className="err">Không tải được kết quả: {r.error}</p>;
  if (!r.data) return <p className="muted">Đang tải...</p>;
  const s = r.data;
  const n = s.labels.items.length;
  const wrong = s.verdicts.wrong;
  return (
    <div className="results">
      <header className="rhead">
        <h2>Lần chạy {s.run.name}</h2>
        <p>
          {s.run.model}, effort {s.run.reasoning_effort}; {s.run.clips.length} clip, {n} nhãn, {s.run.calls} lần gọi API
          {s.run.errors ? `, ${s.run.errors} lỗi` : ""}, tổng {usd(s.run.cost_usd)}. {s.verdicts.none ? `${s.verdicts.none} nhãn chưa duyệt. ` : "Đã duyệt hết. "}
          {wrong ? `${wrong} nhãn sai.` : ""}
        </p>
      </header>
      <div className="figs">
        <figure className="fig" style={{ flex: "1 1 0px", minWidth: "min(100%, 380px)" }}>
          <figcaption>
            <b>Kết quả người duyệt</b>
            <span>số nhãn theo kết quả, từng clip</span>
          </figcaption>
          <VerdictBars s={s} />
        </figure>
        <figure className="fig" style={{ flex: "1.4 1 0px", minWidth: "min(100%, 480px)" }}>
          <figcaption>
            <b>Chi phí API</b>
            <span>theo clip và bước; gồm cả nhãn cũ đã bị thay khi gộp keyframe</span>
          </figcaption>
          <CostBars s={s} />
        </figure>
        <figure className="fig wide">
          <figcaption>
            <b>Điểm VLM tự chấm so với người duyệt</b>
            <span>mỗi chấm một nhãn, vị trí là điểm thấp nhất của lượt đó; vạch đứt là 0.70; bấm chấm để mở keyframe</span>
          </figcaption>
          <ScoreStrips items={s.labels.items} onOpen={onOpen} />
        </figure>
        <figure className="fig wide">
          <figcaption>
            <b>VLM và tracker cut-in lệch nhau</b>
            <span>
              câu CoC và tracker nói khác nhau về cut-in trong cửa sổ {s.window_s[0]} s trước, {s.window_s[1]} s sau keyframe; kết quả duyệt cho biết bên nào đúng; bấm để mở
            </span>
          </figcaption>
          <Disagreements s={s} onOpen={onOpen} />
        </figure>
        <figure className="fig wide">
          <figcaption>
            <b>Mọi nhãn</b>
            <span>bấm một dòng để mở bước Người duyệt của keyframe đó</span>
          </figcaption>
          <LabelsTable items={s.labels.items} kf={null} onPick={(t, c) => onOpen(c ?? s.labels.items[0].clip_id, t)} showClip />
        </figure>
      </div>
    </div>
  );
}
